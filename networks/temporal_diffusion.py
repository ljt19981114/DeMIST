import math
import torch
from torch import nn
import torch.nn.functional as F


class ResBlock1d(nn.Module):
    def __init__(self, in_ch, out_ch, emb_ch, dropout=0.1):
        super(ResBlock1d, self).__init__()
        self.in_ch = in_ch
        self.out_ch = out_ch
        self.norm1 = nn.GroupNorm(num_groups=8, num_channels=in_ch)
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size=3, padding=1)
        self.norm2 = nn.GroupNorm(num_groups=8, num_channels=out_ch)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size=3, padding=1)
        self.emb_proj = nn.Linear(emb_ch, out_ch * 2)
        self.skip = nn.Conv1d(in_ch, out_ch, kernel_size=1) if in_ch != out_ch else nn.Identity()

    def forward(self, x, emb):
        h = self.conv1(F.silu(self.norm1(x)))
        emb_out = self.emb_proj(emb).unsqueeze(-1)
        scale, shift = emb_out.chunk(2, dim=1)
        h = self.norm2(h)
        h = h * (1 + scale) + shift
        h = self.conv2(self.dropout(F.silu(h)))
        return h + self.skip(x)


class AttentionBlock1d(nn.Module):
    def __init__(self, channels, num_heads=4):
        super(AttentionBlock1d, self).__init__()
        self.norm = nn.GroupNorm(num_groups=8, num_channels=channels)
        self.attn = nn.MultiheadAttention(embed_dim=channels, num_heads=num_heads, batch_first=True)

    def forward(self, x):
        # x: (b, c, t)
        h = self.norm(x)
        h = h.permute(0, 2, 1)  # (b, t, c)
        h, _ = self.attn(h, h, h, need_weights=False)
        h = h.permute(0, 2, 1)
        return x + h


class Downsample1d(nn.Module):
    def __init__(self, in_ch, out_ch):
        super(Downsample1d, self).__init__()
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size=3, stride=2, padding=1)

    def forward(self, x):
        return self.conv(x)


class Upsample1d(nn.Module):
    def __init__(self, in_ch, out_ch):
        super(Upsample1d, self).__init__()
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size=3, padding=1)

    def forward(self, x, target_len):
        x = F.interpolate(x, size=target_len, mode="linear", align_corners=False)
        return self.conv(x)


class DhariwalTemporalUNet(nn.Module):
    def __init__(self, hidden_dim, emb_ch, dropout=0.1):
        super(DhariwalTemporalUNet, self).__init__()
        self.in_conv = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1)

        self.res1 = ResBlock1d(hidden_dim, hidden_dim, emb_ch, dropout)
        self.down1 = Downsample1d(hidden_dim, hidden_dim * 2)
        self.res2 = ResBlock1d(hidden_dim * 2, hidden_dim * 2, emb_ch, dropout)
        self.down2 = Downsample1d(hidden_dim * 2, hidden_dim * 3)
        self.res3 = ResBlock1d(hidden_dim * 3, hidden_dim * 3, emb_ch, dropout)
        self.attn3 = AttentionBlock1d(hidden_dim * 3)

        self.up1 = Upsample1d(hidden_dim * 3, hidden_dim * 2)
        self.res4 = ResBlock1d(hidden_dim * 4, hidden_dim * 2, emb_ch, dropout)
        self.up2 = Upsample1d(hidden_dim * 2, hidden_dim)
        self.res5 = ResBlock1d(hidden_dim * 2, hidden_dim, emb_ch, dropout)

        self.out_norm = nn.GroupNorm(num_groups=8, num_channels=hidden_dim)
        self.out_conv = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1)

    def forward(self, x, emb):
        # x: (b, c, t)
        x = self.in_conv(x)
        skip1 = self.res1(x, emb)
        x = self.down1(skip1)
        skip2 = self.res2(x, emb)
        x = self.down2(skip2)
        x = self.res3(x, emb)
        x = self.attn3(x)

        x = self.up1(x, target_len=skip2.size(-1))
        x = self.res4(torch.cat([x, skip2], dim=1), emb)
        x = self.up2(x, target_len=skip1.size(-1))
        x = self.res5(torch.cat([x, skip1], dim=1), emb)
        x = self.out_conv(F.silu(self.out_norm(x)))
        return x


class TemporalDiffusion(nn.Module):
    def __init__(self, hidden_dim, diffusion_steps=100, sample_steps=50,
                 beta_start=1e-4, beta_end=0.02, cond_dim=None):
        super(TemporalDiffusion, self).__init__()
        self.hidden_dim = hidden_dim
        # x_t as input; refined_mask conditioned via separate projection
        self.x_proj = nn.Linear(1, hidden_dim)
        self.rm_proj = nn.Linear(1, hidden_dim)
        self.emb_channels = hidden_dim * 4
        self.map_layer0 = nn.Linear(hidden_dim, self.emb_channels)
        self.map_layer1 = nn.Linear(self.emb_channels, self.emb_channels)
        self.cond_proj = nn.Linear(cond_dim, self.emb_channels) if cond_dim is not None else None
        self.unet = DhariwalTemporalUNet(hidden_dim, self.emb_channels, dropout=0.1)
        self.eps_proj = nn.Linear(hidden_dim, 1)
        self.register_buffer("residual_mean", torch.tensor(0.0))
        self.register_buffer("residual_std", torch.tensor(1.0))
        self.register_buffer("residual_scale", torch.tensor(1.0))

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
    def timestep_embedding(timesteps, dim):
        half_dim = dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=timesteps.device) * -emb)
        emb = timesteps.float().unsqueeze(1) * emb.unsqueeze(0)
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=1)
        if dim % 2 == 1:
            emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=1)
        return emb

    @staticmethod
    def _flatten_inputs(x_t, refined_mask=None, mask=None, cond_embed=None):
        # Flatten node dimension into batch so diffusion is purely temporal per node.
        # x_t: (b, s, n) or (bn, s)
        if x_t.dim() == 3:
            b, s, n = x_t.size()
            x_f = x_t.permute(0, 2, 1).contiguous().view(b * n, s)
            if refined_mask is not None:
                rm_f = refined_mask.permute(0, 2, 1).contiguous().view(b * n, s)
            else:
                rm_f = None
            if mask is not None:
                mask_f = mask.permute(0, 2, 1).contiguous().view(b * n, s)
            else:
                mask_f = None
            if cond_embed is not None:
                cond_f = cond_embed.view(b * n, -1)
            else:
                cond_f = None
            return x_f, rm_f, mask_f, cond_f, b, n, s
        return x_t, refined_mask, mask, cond_embed, None, None, x_t.size(1)

    def predict_eps(self, x_t, t, refined_mask, cond_embed=None):
        # x_t: (bn, s) or (bn, s, 1)
        if x_t.dim() == 3:
            x_t = x_t.squeeze(-1)
        bn, s = x_t.size()
        if refined_mask is None:
            refined_mask = torch.zeros_like(x_t)
        x_t_emb = self.x_proj(x_t.unsqueeze(-1))
        rm_emb = self.rm_proj(refined_mask.unsqueeze(-1))
        x_t_emb = x_t_emb + rm_emb
        t_emb = self.timestep_embedding(t, self.hidden_dim)
        t_emb = F.silu(self.map_layer0(t_emb))
        t_emb = self.map_layer1(t_emb)
        if self.cond_proj is not None and cond_embed is not None:
            t_emb = t_emb + self.cond_proj(cond_embed)
        h = x_t_emb  # (bn, s, d)

        h = h.permute(0, 2, 1).contiguous()  # (bn, d, s)
        h = self.unet(h, t_emb)
        h = h.permute(0, 2, 1).contiguous()  # (bn, s, d)

        eps = self.eps_proj(h).squeeze(-1)  # (bn, s)
        return eps

    def q_sample(self, x0, t, noise):
        if x0.dim() == 2:
            sqrt_alpha_bar_t = self.sqrt_alpha_bar[t].view(-1, 1)
            sqrt_one_minus_alpha_bar_t = self.sqrt_one_minus_alpha_bar[t].view(-1, 1)
        else:
            sqrt_alpha_bar_t = self.sqrt_alpha_bar[t].view(-1, 1, 1)
            sqrt_one_minus_alpha_bar_t = self.sqrt_one_minus_alpha_bar[t].view(-1, 1, 1)
        return sqrt_alpha_bar_t * x0 + sqrt_one_minus_alpha_bar_t * noise

    def p_sample(self, x_t, t, refined_mask, cond_embed=None):
        b = x_t.size(0)
        t_vec = torch.full((b,), t, device=x_t.device, dtype=torch.long)
        eps = self.predict_eps(x_t, t_vec, refined_mask, cond_embed=cond_embed)
        beta_t = self.betas[t]
        sqrt_one_minus_alpha_bar_t = self.sqrt_one_minus_alpha_bar[t]
        sqrt_recip_alpha_t = self.sqrt_recip_alphas[t]
        model_mean = sqrt_recip_alpha_t * (x_t - (beta_t / sqrt_one_minus_alpha_bar_t) * eps)
        if t == 0:
            return model_mean
        noise = torch.randn_like(x_t)
        if refined_mask is not None:
            noise = noise * refined_mask
        sigma_t = torch.sqrt(beta_t)
        return model_mean + sigma_t * noise

    def forward(self, residual_target, refined_mask, mask=None, cond_embed=None):
        # residual_target: (b, s, n) or (bn, s)
        residual_target = residual_target / self.residual_scale.clamp(min=1e-6)
        residual_target = (residual_target - self.residual_mean) / self.residual_std.clamp(min=1e-6)
        x_f, rm_f, mask_f, cond_f, _, _, _ = self._flatten_inputs(residual_target, refined_mask, mask, cond_embed)
        bn = x_f.size(0)
        t = torch.randint(0, self.diffusion_steps, (bn,), device=x_f.device)
        noise = torch.randn_like(x_f)
        if rm_f is not None:
            noise = noise * rm_f
        x_t = self.q_sample(x_f, t, noise)
        eps_pred = self.predict_eps(x_t, t, rm_f, cond_embed=cond_f)

        if mask_f is not None:
            mask_f = mask_f.float()
            diff = (eps_pred - noise) * mask_f
            denom = mask_f.sum().clamp(min=1.0)
            loss = torch.sum(diff ** 2) / denom
        else:
            loss = torch.mean((eps_pred - noise) ** 2)
        return loss

    def sample(self, refined_mask, cond_embed=None):
        # shape: (b, s, n)
        b, s, n = refined_mask.size()
        x_t = torch.randn((b * n, s), device=refined_mask.device)
        rm_f = refined_mask.permute(0, 2, 1).contiguous().view(b * n, s)
        x_t = x_t * rm_f
        cond_f = cond_embed.view(b * n, -1) if cond_embed is not None else None
        for t in range(self.diffusion_steps - 1, -1, -1):
            x_t = self.p_sample(x_t, t, rm_f, cond_embed=cond_f)
        x_t = x_t * self.residual_std + self.residual_mean
        x_t = x_t * self.residual_scale
        x_t = x_t.view(b, n, s).permute(0, 2, 1).contiguous()
        return x_t

    def sample_ddim(self, refined_mask, eta=0.0, cond_embed=None):
        # Deterministic DDIM-style sampling (eta=0) or stochastic if eta>0.
        b, s, n = refined_mask.size()
        x_t = torch.randn((b * n, s), device=refined_mask.device)
        rm_f = refined_mask.permute(0, 2, 1).contiguous().view(b * n, s)
        x_t = x_t * rm_f
        cond_f = cond_embed.view(b * n, -1) if cond_embed is not None else None
        step_stride = max(1, self.diffusion_steps // self.sample_steps)
        timesteps = list(range(self.diffusion_steps - 1, -1, -step_stride))
        for idx, t in enumerate(timesteps):
            t_prev = timesteps[idx + 1] if idx + 1 < len(timesteps) else -1
            ab_t = self.alpha_bar[t]
            ab_prev = self.alpha_bar[t_prev] if t_prev >= 0 else torch.tensor(1.0, device=x_t.device)
            eps = self.predict_eps(x_t, torch.full((x_t.size(0),), t, device=x_t.device, dtype=torch.long), rm_f, cond_embed=cond_f)
            x0 = (x_t - torch.sqrt(1.0 - ab_t) * eps) / torch.sqrt(ab_t)
            sigma = eta * torch.sqrt((1 - ab_prev) / (1 - ab_t)) * torch.sqrt(1 - ab_t / ab_prev)
            noise = torch.randn_like(x_t) if eta > 0 else torch.zeros_like(x_t)
            x_t = torch.sqrt(ab_prev) * x0 + torch.sqrt(1 - ab_prev - sigma ** 2) * eps + sigma * noise
        x_t = x_t * self.residual_std + self.residual_mean
        x_t = x_t * self.residual_scale
        x_t = x_t.view(b, n, s).permute(0, 2, 1).contiguous()
        return x_t

    def set_residual_stats(self, mean, std):
        self.residual_mean.copy_(mean)
        self.residual_std.copy_(std)

    def set_residual_scale(self, scale):
        self.residual_scale.copy_(scale)
