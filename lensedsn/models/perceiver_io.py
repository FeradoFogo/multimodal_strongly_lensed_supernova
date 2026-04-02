from __future__ import annotations

import torch
from torch import nn

from lensedsn.models.common import CrossAttentionBlock, masked_mean


class PerceiverSelfAttentionBlock(nn.Module):
    def __init__(self, dim: int, heads: int, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads=heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, 4 * dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * dim, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.norm1(x)
        y, _ = self.attn(y, y, y)
        x = x + y
        x = x + self.ffn(self.norm2(x))
        return x


class PerceiverIOFusion(nn.Module):
    def __init__(
        self,
        dim: int = 128,
        num_latents: int = 32,
        depth: int = 4,
        heads: int = 4,
        dropout: float = 0.1,
        output_queries: int = 1,
    ):
        super().__init__()
        self.latents = nn.Parameter(torch.randn(1, num_latents, dim) * 0.02)
        self.query = nn.Parameter(torch.randn(1, output_queries, dim) * 0.02)
        self.cross_in = CrossAttentionBlock(dim, num_heads=heads, dropout=dropout)
        self.self_blocks = nn.ModuleList([PerceiverSelfAttentionBlock(dim, heads=heads, dropout=dropout) for _ in range(depth)])
        self.cross_out = CrossAttentionBlock(dim, num_heads=heads, dropout=dropout)
        self.head = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, 1),
        )

    def forward(self, tokens: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        b = tokens.shape[0]
        latents = self.latents.expand(b, -1, -1)
        key_padding_mask = None if mask is None else ~mask.bool()
        latents = self.cross_in(latents, tokens, key_padding_mask=key_padding_mask)
        for block in self.self_blocks:
            latents = block(latents)
        query = self.query.expand(b, -1, -1)
        out = self.cross_out(query, latents)
        pooled = out.mean(dim=1)
        return self.head(pooled).squeeze(-1)
