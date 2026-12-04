import math
import torch
from torch import nn
import torch.nn.functional as F
from networks.layers.spatial_conv import SpatialConvOrderK
from networks.layers.SeTS import SeTS
from einops import rearrange
    

class DeMISTSimple(nn.Module):
    def __init__(self, sp_degree, time_window, hidden_size, drop_percent, testing=False,
                 diffusion_steps=100, sample_steps=50, beta_start=1e-4, beta_end=0.02,
                 use_diffusion=True):
        super(DeMISTSimple, self).__init__()
        self.testing = testing
        self.time_window = time_window
        self.use_diffusion = use_diffusion

        self.sp_degree = sp_degree
        self.drop_percent = drop_percent

        self.d_hidden = hidden_size  # hidden dim
        self.fc_start = nn.Linear(1, self.d_hidden)

        self.GNN1 = SpatialConvOrderK(c_in=self.d_hidden, c_out=self.d_hidden,
                                       support_len=2, order=1, include_self=True)
        self.GNN2 = SpatialConvOrderK(c_in=self.d_hidden, c_out=self.d_hidden,
                                       support_len=2, order=1, include_self=True)    

        self.relu = nn.ReLU(inplace=True) 
        self.leaky_relu1 = nn.LeakyReLU()

        # SeTS
        self.time_enhance_1 = SeTS()
        self.time_enhance_2 = SeTS()

        # Diffusion conditioning + head
        self.cond_proj = nn.Linear(self.d_hidden, self.d_hidden)
        self.x_proj = nn.Linear(1, self.d_hidden)
        self.t_proj = nn.Linear(self.d_hidden, self.d_hidden)
        self.noise_unet = NoiseUNet(self.d_hidden)
        self.eps_proj = nn.Linear(self.d_hidden, 1)
        self.mean_proj = nn.Linear(self.d_hidden, 1)

        # Diffusion schedule
        self.diffusion_steps = diffusion_steps
        self.sample_steps = min(sample_steps, diffusion_steps)
        betas = torch.linspace(beta_start, beta_end, diffusion_steps, dtype=torch.float32)
        alphas = 1.0 - betas
        alpha_bar = torch.cumprod(alphas, dim=0)
        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alpha_bar", alpha_bar)
        self.register_buffer("sqrt_alpha_bar", torch.sqrt(alpha_bar))
        self.register_buffer("sqrt_one_minus_alpha_bar", torch.sqrt(1.0 - alpha_bar))
        self.register_buffer("sqrt_recip_alphas", torch.sqrt(1.0 / alphas))

    @staticmethod
    def time_aug(x_global, p=0.2):
        batch_size, time_window, num_nodes = x_global.size()

        num_to_mask = int(time_window * p)

        mask_indices = torch.randperm(time_window)[:num_to_mask]
        mask = torch.ones_like(x_global)
        mask[:, mask_indices, :] = 0
        
        x_global_masked = x_global * mask
        
        return x_global_masked

    @staticmethod
    def add_random_edges(A_q, p=0.003):
        num_nodes = A_q.size(0)
        A_q = A_q.detach().clone()
        
        zero_indices = torch.where(A_q == 0)
        
        mask = torch.rand(zero_indices[0].size()) < p
        chosen_indices = torch.where(mask)[0]

        A_q[zero_indices[0][chosen_indices], zero_indices[1][chosen_indices]] = 1
        
        return A_q

    @staticmethod
    def timestep_embedding(timesteps, dim):
        half_dim = dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=timesteps.device) * -emb)
        emb = timesteps.float().unsqueeze(1) * emb.unsqueeze(0)
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=1)
        if dim % 2 == 1:
            emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=1)
        return emb

    def predict_eps(self, x_t, t, cond, A_q, A_h):
        b, s, n = x_t.size()
        x_t = x_t.unsqueeze(-1)
        x_t_emb = self.x_proj(x_t)
        cond_emb = self.cond_proj(cond)
        t_emb = self.timestep_embedding(t, self.d_hidden)
        t_emb = self.t_proj(t_emb).unsqueeze(1).unsqueeze(1).expand(-1, s, n, -1)
        h = x_t_emb + cond_emb + t_emb
        h = h.permute(0, 3, 2, 1)  # b d n s
        h = self.noise_unet(h, [A_q, A_h])
        h = h.permute(0, 3, 2, 1)  # b s n d
        eps = self.eps_proj(h).squeeze(-1)
        return eps

    def q_sample(self, x0, t, noise):
        sqrt_alpha_bar_t = self.sqrt_alpha_bar[t].view(-1, 1, 1)
        sqrt_one_minus_alpha_bar_t = self.sqrt_one_minus_alpha_bar[t].view(-1, 1, 1)
        return sqrt_alpha_bar_t * x0 + sqrt_one_minus_alpha_bar_t * noise

    def p_sample(self, x_t, t, cond, A_q, A_h):
        b = x_t.size(0)
        t_vec = torch.full((b,), t, device=x_t.device, dtype=torch.long)
        eps = self.predict_eps(x_t, t_vec, cond, A_q, A_h)
        beta_t = self.betas[t]
        sqrt_one_minus_alpha_bar_t = self.sqrt_one_minus_alpha_bar[t]
        sqrt_recip_alpha_t = self.sqrt_recip_alphas[t]
        model_mean = sqrt_recip_alpha_t * (x_t - (beta_t / sqrt_one_minus_alpha_bar_t) * eps)
        if t == 0:
            return model_mean
        noise = torch.randn_like(x_t)
        sigma_t = torch.sqrt(beta_t)
        return model_mean + sigma_t * noise

    def encode(self, x_global, x_local, A_q, A_h, khop_index):
        _x_global = x_global.unsqueeze(-1)  # [batch_size, time_window, num_nodes, 1]

        # start MLP
        imputation = self.relu(self.fc_start(_x_global))
        imputation = rearrange(imputation, 'b s n d -> b d s n')

        # SeTS
        imputation = self.time_enhance_1(imputation, x_local, khop_index)

        imputation = rearrange(imputation, 'b d s n -> b d n s')

        # MPNN
        imputation = self.GNN1(imputation, [A_q, A_h])  # b d n s
        imputation = imputation.permute(0, 1, 3, 2)

        # SeTS
        imputation = self.time_enhance_2(imputation, x_local, khop_index)

        # MPNN
        imputation = rearrange(imputation, 'b d s n -> b d n s')
        imputation = self.leaky_relu1(self.GNN2(imputation, [A_q, A_h]))  # b d n s

        imputation = imputation.permute(0, 3, 2, 1)  # b s n d
        cond = imputation
        x0_mean = self.mean_proj(cond).squeeze(-1)
        return x0_mean

    def forward(self, x_global, x_local, A_q, A_h, khop_index, x_target=None):

        b, _, _ = x_global.size()
        x0_mean = self.encode(x_global, x_local, A_q, A_h, khop_index)

        if not self.use_diffusion:
            return x0_mean, 0

        if self.training:
            if x_target is None:
                raise ValueError("x_target must be provided during training for diffusion loss.")
            t = torch.randint(0, self.diffusion_steps, (b,), device=x_global.device)
            residual = x_target - x0_mean
            noise = torch.randn_like(residual)
            x_t = self.q_sample(residual, t, noise)
            eps_pred = self.predict_eps(x_t, t, cond, A_q, A_h)
            diffusion_loss = torch.mean((eps_pred - noise) ** 2)
            residual_pred = (x_t - self.sqrt_one_minus_alpha_bar[t].view(-1, 1, 1) * eps_pred) / \
                      self.sqrt_alpha_bar[t].view(-1, 1, 1)
            x0_pred = x0_mean + residual_pred
            return x0_pred, diffusion_loss

        x_t = torch.randn_like(x_global)
        step_stride = max(1, self.diffusion_steps // self.sample_steps)
        for t in range(self.diffusion_steps - 1, -1, -step_stride):
            x_t = self.p_sample(x_t, t, cond, A_q, A_h)
        x0_pred = x0_mean + x_t
        return x0_pred, 0


class NoiseUNet(nn.Module):
    def __init__(self, hidden_dim):
        super(NoiseUNet, self).__init__()
        self.hidden_dim = hidden_dim

        self.spatial1 = SpatialConvOrderK(c_in=hidden_dim, c_out=hidden_dim,
                                          support_len=2, order=1, include_self=True)
        self.spatial2 = SpatialConvOrderK(c_in=hidden_dim * 2, c_out=hidden_dim * 2,
                                          support_len=2, order=1, include_self=True)
        self.spatial3 = SpatialConvOrderK(c_in=hidden_dim * 2, c_out=hidden_dim * 2,
                                          support_len=2, order=1, include_self=True)
        self.spatial4 = SpatialConvOrderK(c_in=hidden_dim, c_out=hidden_dim,
                                          support_len=2, order=1, include_self=True)

        self.t_in = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1)
        self.t_down = nn.Conv1d(hidden_dim, hidden_dim * 2, kernel_size=3, padding=1, stride=2)
        self.t_mid = nn.Conv1d(hidden_dim * 2, hidden_dim * 2, kernel_size=3, padding=1)
        self.t_up = nn.Conv1d(hidden_dim * 2, hidden_dim, kernel_size=3, padding=1)
        self.t_out = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1)

    def _time_conv(self, x, conv):
        b, c, n, t = x.size()
        x = x.permute(0, 2, 1, 3).contiguous().view(b * n, c, t)
        x = conv(x)
        t2 = x.size(-1)
        x = x.view(b, n, -1, t2).permute(0, 2, 1, 3)
        return x

    def forward(self, x, supports):
        # x: b d n s
        x = self.spatial1(x, supports)
        x = F.relu(self._time_conv(x, self.t_in))
        skip = x

        x = F.relu(self._time_conv(x, self.t_down))
        x = self.spatial2(x, supports)
        x = F.relu(self._time_conv(x, self.t_mid))
        x = self.spatial3(x, supports)

        target_t = skip.size(-1)
        x = x.permute(0, 2, 1, 3).contiguous()
        x = x.view(x.size(0) * x.size(1), x.size(2), x.size(3))
        x = F.interpolate(x, size=target_t, mode="linear", align_corners=False)
        x = x.view(skip.size(0), skip.size(2), -1, target_t).permute(0, 2, 1, 3)

        x = F.relu(self._time_conv(x, self.t_up))
        x = self.spatial4(x, supports)
        x = x + skip
        x = F.relu(self._time_conv(x, self.t_out))
        return x
