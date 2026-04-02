from __future__ import annotations

import torch
from torch import nn

from lensedsn.models.common import CrossAttentionBlock, EncoderOutput, masked_mean
from lensedsn.models.perceiver_io import PerceiverIOFusion


def _stack_modalities(
    encoded: dict[str, EncoderOutput],
    modality_order: list[str],
    add_modality_embeddings: bool = True,
    modality_embeddings: nn.Parameter | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    token_list = []
    mask_list = []
    for i, name in enumerate(modality_order):
        if name not in encoded:
            continue
        tokens = encoded[name].tokens
        mask = encoded[name].mask
        if add_modality_embeddings and modality_embeddings is not None:
            tokens = tokens + modality_embeddings[i].view(1, 1, -1)
        token_list.append(tokens)
        mask_list.append(mask)
    tokens = torch.cat(token_list, dim=1)
    mask = torch.cat(mask_list, dim=1)
    return tokens, mask


class ConcatFusionHead(nn.Module):
    def __init__(self, dim: int, modalities: list[str], dropout: float = 0.1):
        super().__init__()
        self.modalities = modalities
        self.head = nn.Sequential(
            nn.LayerNorm(dim * len(modalities)),
            nn.Linear(dim * len(modalities), 2 * dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * dim, 1),
        )

    def forward(self, encoded: dict[str, EncoderOutput]) -> torch.Tensor:
        pooled = [encoded[name].pooled for name in self.modalities if name in encoded]
        fused = torch.cat(pooled, dim=-1)
        return self.head(fused).squeeze(-1)


class GatedFusionHead(nn.Module):
    def __init__(self, dim: int, modalities: list[str], dropout: float = 0.1):
        super().__init__()
        self.modalities = modalities
        self.gates = nn.ModuleDict({name: nn.Sequential(nn.Linear(dim, dim), nn.Sigmoid()) for name in modalities})
        self.out = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, 2 * dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * dim, 1),
        )

    def forward(self, encoded: dict[str, EncoderOutput]) -> torch.Tensor:
        fused = 0.0
        count = 0
        for name in self.modalities:
            if name in encoded:
                pooled = encoded[name].pooled
                fused = fused + self.gates[name](pooled) * pooled
                count += 1
        fused = fused / max(count, 1)
        return self.out(fused).squeeze(-1)


class TokenFusionTransformerHead(nn.Module):
    def __init__(self, dim: int, modalities: list[str], depth: int = 2, heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.modalities = modalities
        self.modality_embeddings = nn.Parameter(torch.randn(len(modalities), dim) * 0.02)
        self.cls = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=heads,
            dim_feedforward=4 * dim,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=depth)
        self.head = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, 1),
        )

    def forward(self, encoded: dict[str, EncoderOutput]) -> torch.Tensor:
        tokens, mask = _stack_modalities(
            encoded=encoded,
            modality_order=self.modalities,
            add_modality_embeddings=True,
            modality_embeddings=self.modality_embeddings,
        )
        cls = self.cls.expand(tokens.shape[0], -1, -1)
        tokens = torch.cat([cls, tokens], dim=1)
        cls_mask = torch.ones(tokens.shape[0], 1, device=tokens.device, dtype=torch.bool)
        mask = torch.cat([cls_mask, mask.bool()], dim=1)
        out = self.encoder(tokens, src_key_padding_mask=~mask)
        return self.head(out[:, 0]).squeeze(-1)


class CrossAttentionFusionHead(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.1, heads: int = 4):
        super().__init__()
        self.image_from_lc = CrossAttentionBlock(dim, num_heads=heads, dropout=dropout)
        self.lc_from_image = CrossAttentionBlock(dim, num_heads=heads, dropout=dropout)
        self.meta_gate = nn.Sequential(nn.Linear(dim, dim), nn.Sigmoid())
        self.out = nn.Sequential(
            nn.LayerNorm(3 * dim),
            nn.Linear(3 * dim, 2 * dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * dim, 1),
        )

    def forward(self, encoded: dict[str, EncoderOutput]) -> torch.Tensor:
        image = encoded["image"]
        lightcurve = encoded["lightcurve"]
        metadata = encoded["metadata"]

        image_tokens = self.image_from_lc(
            image.tokens,
            lightcurve.tokens,
            key_padding_mask=~lightcurve.mask.bool(),
        )
        lc_tokens = self.lc_from_image(
            lightcurve.tokens,
            image.tokens,
            key_padding_mask=~image.mask.bool(),
        )

        img_pooled = masked_mean(image_tokens, image.mask.bool())
        lc_pooled = masked_mean(lc_tokens, lightcurve.mask.bool())
        meta_pooled = self.meta_gate(metadata.pooled) * metadata.pooled

        fused = torch.cat([img_pooled, lc_pooled, meta_pooled], dim=-1)
        return self.out(fused).squeeze(-1)


class LateFusionHead(nn.Module):
    def __init__(self, dim: int, modalities: list[str], dropout: float = 0.1):
        super().__init__()
        self.modalities = modalities
        self.modality_heads = nn.ModuleDict({
            name: nn.Sequential(
                nn.LayerNorm(dim),
                nn.Linear(dim, dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(dim, 1),
            )
            for name in modalities
        })
        self.weight_net = nn.Sequential(
            nn.Linear(dim * len(modalities), dim),
            nn.GELU(),
            nn.Linear(dim, len(modalities)),
        )

    def forward(self, encoded: dict[str, EncoderOutput]) -> torch.Tensor:
        pooled = []
        logits = []
        present_modalities = []
        for name in self.modalities:
            if name in encoded:
                pooled.append(encoded[name].pooled)
                logits.append(self.modality_heads[name](encoded[name].pooled))
                present_modalities.append(name)

        stacked_pooled = torch.cat(pooled, dim=-1)
        weights = torch.softmax(self.weight_net(stacked_pooled), dim=-1)

        stacked_logits = torch.cat(logits, dim=-1)
        if weights.shape[-1] != stacked_logits.shape[-1]:
            weights = weights[:, : stacked_logits.shape[-1]]
        return (weights * stacked_logits).sum(dim=-1)


class PerceiverIOFusionHead(nn.Module):
    def __init__(self, dim: int, modalities: list[str], num_latents: int = 32, depth: int = 4, heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.modalities = modalities
        self.modality_embeddings = nn.Parameter(torch.randn(len(modalities), dim) * 0.02)
        self.fusion = PerceiverIOFusion(
            dim=dim,
            num_latents=num_latents,
            depth=depth,
            heads=heads,
            dropout=dropout,
        )

    def forward(self, encoded: dict[str, EncoderOutput]) -> torch.Tensor:
        tokens, mask = _stack_modalities(
            encoded=encoded,
            modality_order=self.modalities,
            add_modality_embeddings=True,
            modality_embeddings=self.modality_embeddings,
        )
        return self.fusion(tokens, mask=mask.bool())
