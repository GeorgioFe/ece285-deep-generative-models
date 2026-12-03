"""Small time-conditioned convolutional U-Net built from scratch for epsilon prediction."""
import math

import torch
from torch import nn
from torch.nn import functional as F


class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        half = self.dim // 2
        frequencies = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t.device).float()
            / max(half - 1, 1)
        )
        angles = t.float()[:, None] * frequencies[None, :]
        embedding = torch.cat([angles.sin(), angles.cos()], dim=1)
        return F.pad(embedding, (0, self.dim - embedding.shape[1]))


class ResBlock(nn.Module):
    def __init__(self, in_channels, out_channels, time_dim):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.time_proj = nn.Linear(time_dim, out_channels)
        self.norm2 = nn.GroupNorm(8, out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.skip = (nn.Conv2d(in_channels, out_channels, 1)
                     if in_channels != out_channels else nn.Identity())

    def forward(self, x, t_embed):
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.time_proj(F.silu(t_embed))[:, :, None, None]
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.skip(x)


class AttentionBlock(nn.Module):
    def __init__(self, channels, heads=4):
        super().__init__()
        if channels % heads != 0:
            raise ValueError("Channels must be divisible by attention heads")
        self.heads = heads
        self.norm = nn.GroupNorm(8, channels)
        self.qkv = nn.Conv2d(channels, channels * 3, 1)
        self.proj = nn.Conv2d(channels, channels, 1)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x):
        b, c, h, w = x.shape
        qkv = self.qkv(self.norm(x)).reshape(b, 3, self.heads, c // self.heads, h * w)
        q, k, v = qkv.unbind(dim=1)
        q, k, v = (tensor.transpose(-2, -1) for tensor in (q, k, v))
        result = F.scaled_dot_product_attention(q, k, v)
        result = result.transpose(-2, -1).reshape(b, c, h, w)
        return x + self.proj(result)


class DiffusionUNet(nn.Module):
    """128 or 64 px inputs; attention only at the 1/8-resolution bottleneck."""
    def __init__(self, base_channels=32, time_embed_dim=128):
        super().__init__()
        c = base_channels
        if c % 8 != 0:
            raise ValueError("base_channels must be a multiple of eight")
        self.time_mlp = nn.Sequential(
            SinusoidalTimeEmbedding(time_embed_dim),
            nn.Linear(time_embed_dim, time_embed_dim * 2), nn.SiLU(),
            nn.Linear(time_embed_dim * 2, time_embed_dim),
        )
        self.input = nn.Conv2d(3, c, 3, padding=1)
        self.enc1 = ResBlock(c, c, time_embed_dim)
        self.down1 = nn.Conv2d(c, c, 4, stride=2, padding=1)
        self.enc2 = ResBlock(c, c * 2, time_embed_dim)
        self.down2 = nn.Conv2d(c * 2, c * 2, 4, stride=2, padding=1)
        self.enc3 = ResBlock(c * 2, c * 4, time_embed_dim)
        self.down3 = nn.Conv2d(c * 4, c * 4, 4, stride=2, padding=1)
        self.mid1 = ResBlock(c * 4, c * 4, time_embed_dim)
        self.attn = AttentionBlock(c * 4)
        self.mid2 = ResBlock(c * 4, c * 4, time_embed_dim)
        self.up3 = nn.ConvTranspose2d(c * 4, c * 4, 4, stride=2, padding=1)
        self.dec3 = ResBlock(c * 8, c * 4, time_embed_dim)
        self.up2 = nn.ConvTranspose2d(c * 4, c * 2, 4, stride=2, padding=1)
        self.dec2 = ResBlock(c * 4, c * 2, time_embed_dim)
        self.up1 = nn.ConvTranspose2d(c * 2, c, 4, stride=2, padding=1)
        self.dec1 = ResBlock(c * 2, c, time_embed_dim)
        self.output = nn.Sequential(nn.GroupNorm(8, c), nn.SiLU(), nn.Conv2d(c, 3, 3, padding=1))

    def forward(self, x, t):
        if x.shape[-1] % 8 or x.shape[-2] % 8:
            raise ValueError("Height and width must be divisible by eight")
        te = self.time_mlp(t)
        s1 = self.enc1(self.input(x), te)
        s2 = self.enc2(self.down1(s1), te)
        s3 = self.enc3(self.down2(s2), te)
        y = self.mid2(self.attn(self.mid1(self.down3(s3), te)), te)
        y = self.dec3(torch.cat([self.up3(y), s3], dim=1), te)
        y = self.dec2(torch.cat([self.up2(y), s2], dim=1), te)
        y = self.dec1(torch.cat([self.up1(y), s1], dim=1), te)
        return self.output(y)


def build_model(config):
    return DiffusionUNet(int(config["base_channels"]), int(config["time_embed_dim"]))
