import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint


class ResBlock(nn.Module):
    """
    Residual Block with timestep embedding injection.

    Input:  x (B, C_in, H, W), t_emb (B, t_emb_dim)
    Output: (B, C_out, H, W)
    """

    def __init__(self, c_in, c_out, t_emb_dim=512, dropout=0.0, use_checkpoint=False):
        super().__init__()
        self.use_checkpoint = use_checkpoint

        # Block 1
        self.norm1 = nn.GroupNorm(32, c_in)
        self.act1 = nn.SiLU()
        self.conv1 = nn.Conv2d(c_in, c_out, 3, 1, 1)

        # Timestep projection: SiLU → Linear
        self.t_proj = nn.Sequential(
            nn.SiLU(),
            nn.Linear(t_emb_dim, c_out),
        )

        # Block 2
        self.norm2 = nn.GroupNorm(32, c_out)
        self.act2 = nn.SiLU()
        self.drop = nn.Dropout(dropout)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, 1, 1)

        # Skip connection
        self.skip = nn.Conv2d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, x, t_emb):
        if self.training and self.use_checkpoint:
            return checkpoint(self._forward, x, t_emb, use_reentrant=False)
        return self._forward(x, t_emb)

    def _forward(self, x, t_emb):
        h = self.conv1(self.act1(self.norm1(x)))
        h = h + self.t_proj(t_emb)[:, :, None, None]
        h = self.conv2(self.drop(self.act2(self.norm2(h))))
        return h + self.skip(x)


class SelfAttention(nn.Module):
    """
    Self-Attention block used in the bottleneck (12x12 resolution).
    """

    def __init__(self, channels, num_heads=8):
        super().__init__()
        self.num_heads = num_heads
        self.scale = (channels // num_heads) ** -0.5

        self.norm = nn.GroupNorm(32, channels)
        self.qkv = nn.Conv2d(channels, channels * 3, 1)
        self.proj = nn.Conv2d(channels, channels, 1)

    def forward(self, x):
        B, C, H, W = x.shape
        h = self.norm(x)
        qkv = self.qkv(h).reshape(B, 3, self.num_heads, C // self.num_heads, H * W)
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]

        # q, k, v: (B, num_heads, head_dim, H*W)
        attn = (q.transpose(-1, -2) @ k) * self.scale   # (B, nh, H*W, H*W)
        attn = attn.softmax(dim=-1)
        h = (v @ attn.transpose(-1, -2)).reshape(B, C, H, W)

        return x + self.proj(h)
