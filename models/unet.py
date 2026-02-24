import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .resblock import ResBlock, SelfAttention


class Downsample(nn.Module):
    """Spatial downsample via stride-2 convolution."""

    def __init__(self, channels):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 3, stride=2, padding=1)

    def forward(self, x):
        return self.conv(x)


class Upsample(nn.Module):
    """Spatial upsample via nearest interpolation + convolution."""

    def __init__(self, channels):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 3, stride=1, padding=1)

    def forward(self, x):
        x = F.interpolate(x, scale_factor=2, mode="nearest")
        return self.conv(x)


class UNet(nn.Module):
    """
    Residual Diffusion UNet (~25M params, lightweight).

    Input:  (B, 6, 192, 192)  — concat(noisy_residual, I_hat)
    Output: (B, 3, 192, 192)  — predicted noise ε_θ

    Timestep: sinusoidal(dim=256) → MLP → 512-d embedding injected into every ResBlock.

    Architecture (from spec §3):
        Encoder:  Level 0‒3, each with 2×ResBlock + Downsample
        Bottleneck: ResBlock(256→512) + SelfAttention(512) + ResBlock(512→256)
        Decoder:  Level 3‒0, each with Upsample + skip-concat + 2×ResBlock
        Output:   GroupNorm → SiLU → Conv2d → 3ch
    """

    def __init__(
        self,
        in_ch=6,
        out_ch=3,
        t_emb_dim=512,
        dropout=0.0,
        use_checkpoint=False,
    ):
        super().__init__()

        ckpt = use_checkpoint
        d = dropout
        te = t_emb_dim

        # ── Timestep Embedding ──────────────────────────────────────────
        self.time_embed = nn.Sequential(
            nn.Linear(256, t_emb_dim),
            nn.SiLU(),
            nn.Linear(t_emb_dim, t_emb_dim),
        )

        # ── Encoder Level 0: 192×192 ───────────────────────────────────
        self.in_conv = nn.Conv2d(in_ch, 64, 3, 1, 1)
        self.enc0_res1 = ResBlock(64, 64, te, d, ckpt)
        self.enc0_res2 = ResBlock(64, 64, te, d, ckpt)
        self.down0 = Downsample(64)                          # → 96×96

        # ── Encoder Level 1: 96×96 ─────────────────────────────────────
        self.enc1_res1 = ResBlock(64, 128, te, d, ckpt)
        self.enc1_res2 = ResBlock(128, 128, te, d, ckpt)
        self.down1 = Downsample(128)                         # → 48×48

        # ── Encoder Level 2: 48×48 ─────────────────────────────────────
        self.enc2_res1 = ResBlock(128, 256, te, d, ckpt)
        self.enc2_res2 = ResBlock(256, 256, te, d, ckpt)
        self.down2 = Downsample(256)                         # → 24×24

        # ── Encoder Level 3: 24×24 ─────────────────────────────────────
        self.enc3_res1 = ResBlock(256, 256, te, d, ckpt)
        self.enc3_res2 = ResBlock(256, 256, te, d, ckpt)
        self.down3 = Downsample(256)                         # → 12×12

        # ── Bottleneck: 12×12 ──────────────────────────────────────────
        self.mid_res1 = ResBlock(256, 512, te, d, ckpt)
        self.mid_attn = SelfAttention(512, num_heads=8)
        self.mid_res2 = ResBlock(512, 256, te, d, ckpt)

        # ── Decoder Level 3: 12×12 → 24×24 ────────────────────────────
        self.up3 = Upsample(256)
        self.dec3_res1 = ResBlock(512, 256, te, d, ckpt)     # 256+256 skip
        self.dec3_res2 = ResBlock(256, 256, te, d, ckpt)

        # ── Decoder Level 2: 24×24 → 48×48 ────────────────────────────
        self.up2 = Upsample(256)
        self.dec2_res1 = ResBlock(512, 256, te, d, ckpt)     # 256+256 skip
        self.dec2_res2 = ResBlock(256, 128, te, d, ckpt)

        # ── Decoder Level 1: 48×48 → 96×96 ────────────────────────────
        self.up1 = Upsample(128)
        self.dec1_res1 = ResBlock(256, 128, te, d, ckpt)     # 128+128 skip
        self.dec1_res2 = ResBlock(128, 64, te, d, ckpt)

        # ── Decoder Level 0: 96×96 → 192×192 ──────────────────────────
        self.up0 = Upsample(64)
        self.dec0_res1 = ResBlock(128, 64, te, d, ckpt)      # 64+64 skip
        self.dec0_res2 = ResBlock(64, 64, te, d, ckpt)

        # ── Output Head ────────────────────────────────────────────────
        self.out_norm = nn.GroupNorm(32, 64)
        self.out_act = nn.SiLU()
        self.out_conv = nn.Conv2d(64, out_ch, 3, 1, 1)

    # ------------------------------------------------------------------ #
    @staticmethod
    def sinusoidal_embedding(t, dim=256):
        """Sinusoidal positional embedding for timestep *t* (B,)."""
        half = dim // 2
        freqs = torch.exp(
            torch.arange(half, device=t.device, dtype=torch.float32)
            * -(math.log(10000.0) / (half - 1))
        )
        args = t[:, None].float() * freqs[None, :]
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)

    # ------------------------------------------------------------------ #
    def forward(self, x, t):
        """
        Parameters
        ----------
        x : (B, 6, H, W)  — concat(noisy_residual, I_hat)
        t : (B,)           — integer timesteps

        Returns
        -------
        (B, 3, H, W) — predicted noise ε_θ
        """
        t_emb = self.time_embed(self.sinusoidal_embedding(t, dim=256))

        # ── Encoder ────────────────────────────────────────────────────
        h = self.in_conv(x)
        h = self.enc0_res1(h, t_emb)
        h = self.enc0_res2(h, t_emb)
        skip0 = h
        h = self.down0(h)

        h = self.enc1_res1(h, t_emb)
        h = self.enc1_res2(h, t_emb)
        skip1 = h
        h = self.down1(h)

        h = self.enc2_res1(h, t_emb)
        h = self.enc2_res2(h, t_emb)
        skip2 = h
        h = self.down2(h)

        h = self.enc3_res1(h, t_emb)
        h = self.enc3_res2(h, t_emb)
        skip3 = h
        h = self.down3(h)

        # ── Bottleneck ─────────────────────────────────────────────────
        h = self.mid_res1(h, t_emb)
        h = self.mid_attn(h)
        h = self.mid_res2(h, t_emb)

        # ── Decoder ────────────────────────────────────────────────────
        h = self.up3(h)
        h = torch.cat([h, skip3], dim=1)
        h = self.dec3_res1(h, t_emb)
        h = self.dec3_res2(h, t_emb)

        h = self.up2(h)
        h = torch.cat([h, skip2], dim=1)
        h = self.dec2_res1(h, t_emb)
        h = self.dec2_res2(h, t_emb)

        h = self.up1(h)
        h = torch.cat([h, skip1], dim=1)
        h = self.dec1_res1(h, t_emb)
        h = self.dec1_res2(h, t_emb)

        h = self.up0(h)
        h = torch.cat([h, skip0], dim=1)
        h = self.dec0_res1(h, t_emb)
        h = self.dec0_res2(h, t_emb)

        # ── Output ─────────────────────────────────────────────────────
        return self.out_conv(self.out_act(self.out_norm(h)))
