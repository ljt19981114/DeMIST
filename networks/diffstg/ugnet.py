# -*- coding: utf-8 -*-

import torch.nn as nn
import torch
import math
import torch.nn.init as init

from .graph_algo import *

"""
Implementation of UGnet
Tcnblock: extract time feature
SpatialBlock: extract the spatial feature
"""

def TimeEmbedding(timesteps: torch.Tensor, embedding_dim: int):
    """
    This matches the implementation in Denoising Diffusion Probabilistic Models:
    From Fairseq.
    Build sinusoidal embeddings.
    This matches the implementation in tensor2tensor, but differs slightly
    from the description in Section 3.5 of "Attention Is All You Need".
    """
    assert len(timesteps.shape) == 1

    half_dim = embedding_dim // 2
    emb = math.log(10000) / (half_dim - 1)
    emb = torch.exp(torch.arange(half_dim, dtype=torch.float32) * -emb)
    emb = emb.to(device=timesteps.device)
    emb = timesteps.float()[:, None] * emb[None, :]
    emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=1)
    if embedding_dim % 2 == 1:  # zero pad
        emb = torch.nn.functional.pad(emb, (0, 1, 0, 0))
    return emb


class SpatialBlock(nn.Module):
    def __init__(self, ks, c_in, c_out):
        super(SpatialBlock, self).__init__()
        self.theta = nn.Parameter(torch.FloatTensor(c_in, c_out, ks))
        self.b = nn.Parameter(torch.FloatTensor(1, c_out, 1, 1))
        self.reset_parameters()

    def reset_parameters(self):
        init.kaiming_uniform_(self.theta, a=math.sqrt(5))
        fan_in, _ = init._calculate_fan_in_and_fan_out(self.theta)
        bound = 1 / math.sqrt(fan_in)
        init.uniform_(self.b, -bound, bound)

    def forward(self, x, Lk):
        # x: [b, c_in, time, n_nodes]
        # Lk: [3, n_nodes, n_nodes]
        if len(Lk.shape) == 2: # if supports_len == 1:
            Lk=Lk.unsqueeze(0)
        x_c = torch.einsum("knm,bitm->bitkn", Lk, x)
        x_gc = torch.einsum("iok,bitkn->botn", self.theta,
                            x_c) + self.b  # [b, c_out, time, n_nodes]
        return torch.relu(x_gc + x)

class Chomp(nn.Module):
    def __init__(self, chomp_size):
        super().__init__()
        self.chomp_size = chomp_size
    def forward(self, x):
        return x[:, :, :, : -self.chomp_size]


class TcnBlock(nn.Module):
    def __init__(self, c_in, c_out, kernel_size, dilation_size=1, droupout=0.0):
        super().__init__()
        self.kernel_size = kernel_size
        self.dilation_size = dilation_size
        self.padding = (self.kernel_size - 1) * self.dilation_size

        self.conv = nn.Conv2d(c_in, c_out, kernel_size=(3, self.kernel_size), padding=(1, self.padding), dilation=(1, self.dilation_size))

        self.chomp = Chomp(self.padding)
        self.drop =  nn.Dropout(droupout)

        self.net = nn.Sequential(self.conv, self.chomp, self.drop)

        self.shortcut = nn.Conv2d(c_in, c_out, kernel_size=(1, 1)) if c_in != c_out else None


    def forward(self, x):
        # x: (B, C_in, V, T) -> (B, C_out, V, T)
        out = self.net(x)
        x_skip = x if self.shortcut is None else self.shortcut(x)

        return out + x_skip

class ResidualBlock(nn.Module):
    def __init__(self, c_in, c_out, config, kernel_size=3):
        """
        :param c_in: in channels
        :param c_out: out channels
        :param kernel_size:
        TCN convolution
            input: (B, c_in, V, T)
            output:(B, c_out, V, T)
        """
        super().__init__()
        self.tcn1 = TcnBlock(c_in, c_out, kernel_size=kernel_size)
        self.tcn2 = TcnBlock(c_out, c_out, kernel_size=kernel_size)
        self.shortcut = nn.Identity() if c_in == c_out else nn.Conv2d(c_in, c_out, (1,1))
        self.t_conv = nn.Conv2d(config.d_h, c_out, (1,1))
        self.spatial = SpatialBlock(config.supports_len, c_out, c_out)
        self.cond_dim = getattr(config, "cond_dim", None)
        self.cond_film = nn.Linear(self.cond_dim, 2 * c_out) if self.cond_dim is not None else None
        self.gate_h_proj = nn.Linear(c_out, c_out) if self.cond_dim is not None else None
        self.gate_t_proj = nn.Linear(config.d_h, c_out) if self.cond_dim is not None else None
        self.gate_m_proj = nn.Linear(self.cond_dim, c_out) if self.cond_dim is not None else None
        self.gate_out = nn.Linear(c_out, 1) if self.cond_dim is not None else None

        self.norm = nn.LayerNorm(c_out)
    def forward(self, x, t, A_hat, cond=None):
        # x: (B, c_in, V, T), return (B, c_out, V, T)

        h = self.tcn1(x)

        h += self.t_conv(t[:, :, None, None])

        h = self.tcn2(h)

        h = self.norm(h.transpose(1,3)).transpose(1,3) # (B, c_out, V, T)
        if self.cond_film is not None and cond is not None:
            # Relevance-gated FiLM: nodes can ignore multimodal semantics when they are not aligned
            # with the current denoising state and timestep.
            h_base = h
            film = self.cond_film(cond).permute(0, 2, 1).unsqueeze(-1)  # (B, 2*c_out, V, 1)
            gamma, beta = torch.chunk(film, 2, dim=1)
            h_film = h_base * (1.0 + gamma) + beta

            h_pool = h_base.mean(dim=-1).permute(0, 2, 1)  # (B, V, c_out)
            t_nodes = t.unsqueeze(1).expand(-1, cond.size(1), -1)  # (B, V, d_h)
            gate_hidden = self.gate_h_proj(h_pool)
            gate_time = self.gate_t_proj(t_nodes)
            gate_mm = self.gate_m_proj(cond)
            gate_logits = self.gate_out(torch.tanh(gate_hidden + gate_time + gate_mm))
            gate = torch.sigmoid(gate_logits).permute(0, 2, 1).unsqueeze(-1)  # (B, 1, V, 1)
            h = h_base + gate * (h_film - h_base)

        h = h.transpose(2,3) #(B, c_out, V, T)
        h = self.spatial(h, A_hat).transpose(2,3) # (B, c_out, V, T)
        return h + self.shortcut(x)

class DownBlock(nn.Module):
    def __init__(self, c_in, c_out, config):
        """
        :param c_in: in channels, out channels
        :param c_out:
        """
        super().__init__()
        self.res = ResidualBlock(c_in, c_out, config, kernel_size=3)

    def forward(self, x, t, supports, cond=None):
        # x: (B, c_in, V, T), return (B, c_out, V, T)

        return self.res(x, t, supports, cond=cond)

class Downsample(nn.Module):
    def __init__(self, c_in):
        super().__init__()
        self.conv = nn.Conv2d(c_in, c_in,  kernel_size= (1,3), stride=(1,2), padding=(0,1))

    def forward(self, x: torch.Tensor, t: torch.Tensor, supports, cond=None):
        _ = t
        _ = supports
        _ = cond
        return self.conv(x)


class  UpBlock(nn.Module):
    def __init__(self, c_in, c_out, config):
        super().__init__()
        self.res = ResidualBlock(c_in + c_out, c_out, config, kernel_size=3)

    def forward(self, x, t, supports, cond=None):
        return self.res(x, t, supports, cond=cond)

class Upsample(nn.Module):
    def __init__(self, c_in):
        super().__init__()
        self.conv = nn.ConvTranspose2d(c_in, c_in, (1, 4), (1, 2), (0, 1))

    def forward(self, x, t, supports, cond=None):
        _ = t
        _ = supports
        _ = cond
        return  self.conv(x)

class MiddleBlock(nn.Module):
    def __init__(self, c_in, config):
        super().__init__()
        self.res1 = ResidualBlock(c_in, c_in, config, kernel_size=3)
        self.res2 = ResidualBlock(c_in, c_in, config, kernel_size=3)

    def forward(self, x, t, supports, cond=None):
        x = self.res1(x, t, supports, cond=cond)

        x = self.res2(x, t, supports, cond=cond)

        return x


class UGnet(nn.Module):
    def __init__(self, config) -> None:
        super().__init__()
        self.config = config
        d_h = self.d_h = config.d_h
        self.T_p = config.T_p
        self.T_h = config.T_h
        T = self.T_p + self.T_h
        F = self.F = config.F
        self.cond_dim = getattr(config, "cond_dim", None)
        self.use_anchor_mask_cond = getattr(config, "use_anchor_mask_cond", False)

        self.n_blocks = config.get('n_blocks', 2)

        # number of resolutions
        n_resolutions = len(config.channel_multipliers)

        # first half of U-Net = decreasing resolution
        down = []
        # number of channels
        out_channels = in_channels = self.d_h
        for i in range(n_resolutions):
            out_channels = in_channels * config.channel_multipliers[i]
            for _ in range(self.n_blocks):
                down.append(DownBlock(in_channels, out_channels, config))
                in_channels = out_channels

            # down sample at all resolution except the last
            if i < n_resolutions - 1:
                down.append(Downsample(in_channels))

        self.down = nn.ModuleList(down)

        self.middle = MiddleBlock(out_channels, config)

        # #### Second half of U-Net - increasing resolution
        up = []
        in_channels = out_channels
        for i in reversed(range(n_resolutions)):
            out_channels = in_channels
            for _ in range(self.n_blocks):
                up.append(UpBlock(in_channels, out_channels, config))

            out_channels = in_channels // config.channel_multipliers[i]
            up.append(UpBlock(in_channels, out_channels, config))
            in_channels = out_channels
            # up sample at all resolution except last
            if i > 0:
                up.append(Upsample(in_channels))

        self.up = nn.ModuleList(up)

        x_proj_in = (2 * self.F + 1) if self.use_anchor_mask_cond else self.F
        self.x_proj = nn.Conv2d(x_proj_in, self.d_h, (1,1))
        out_time_dim = T if self.use_anchor_mask_cond else 2 * T
        self.out = nn.Sequential(nn.Conv2d(self.d_h, self.F, (1,1)),
                                 nn.Linear(out_time_dim, T),)
        # supports provided at forward time
        config.supports_len = 2


    def forward(self, x: torch.Tensor, t: torch.Tensor, c):
        """
        :param x: x_t of current diffusion step, (B, F, V, T)
        :param t: diffsusion step
        :param c: condition information
            used information in c:
                x_masked: (B, F, V, T)
        :return:
        """

        if len(c) == 5:
            x_primary, pos_w, pos_d, supports, cond_embed = c  # supports: (2, V, V)
            obs_mask = None
        elif len(c) == 6:
            x_primary, obs_mask, pos_w, pos_d, supports, cond_embed = c  # supports: (2, V, V)
        else:
            raise ValueError(f"Unexpected condition tuple length: {len(c)}")

        _ = pos_w
        _ = pos_d

        if self.use_anchor_mask_cond:
            if obs_mask is None:
                obs_mask = torch.zeros(
                    x.size(0), 1, x.size(2), x.size(3), device=x.device, dtype=x.dtype
                )
            x = torch.cat((x, x_primary, obs_mask), dim=1)
        else:
            x = torch.cat((x, x_primary), dim=3)

        x = self.x_proj(x)

        t = TimeEmbedding(t, self.d_h)

        h = [x]

        supports = supports

        for m in self.down:
            x = m(x, t, supports, cond=cond_embed)
            h.append(x)

        x = self.middle(x, t, supports, cond=cond_embed)

        for m in self.up:
            if isinstance(m,  Upsample):
                x = m(x, t, supports, cond=cond_embed)
            else:
                s =h.pop()
                x = torch.cat((x, s), dim=1)
                x = m(x, t, supports, cond=cond_embed)

        e = self.out(x)
        return e
