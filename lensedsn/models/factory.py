from __future__ import annotations

from typing import Any

import torch
from torch import nn

from lensedsn.models.encoders import ImageSequenceEncoder, LightCurveEncoder, MetadataEncoder
from lensedsn.models.fusion import (
    ConcatFusionHead,
    CrossAttentionFusionHead,
    GatedFusionHead,
    LateFusionHead,
    PerceiverIOFusionHead,
    TokenFusionTransformerHead,
)


class MultimodalClassifier(nn.Module):
    def __init__(
        self,
        image_encoder: nn.Module,
        lightcurve_encoder: nn.Module,
        metadata_encoder: nn.Module,
        fusion_head: nn.Module,
        modality_dropout: float = 0.0,
    ):
        super().__init__()
        self.image_encoder = image_encoder
        self.lightcurve_encoder = lightcurve_encoder
        self.metadata_encoder = metadata_encoder
        self.fusion_head = fusion_head
        self.modality_dropout = modality_dropout

    def _apply_modality_dropout(self, output):
        if not self.training or self.modality_dropout <= 0:
            return output
        keep = (torch.rand(output.pooled.shape[0], 1, device=output.pooled.device) > self.modality_dropout).float()
        output.pooled = output.pooled * keep
        output.tokens = output.tokens * keep.unsqueeze(1)
        return output

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        encoded = {}
        image = self._apply_modality_dropout(self.image_encoder(batch["images"], batch.get("time_mask")))
        lightcurve = self._apply_modality_dropout(self.lightcurve_encoder(batch["lightcurve"], batch.get("time_mask")))
        metadata = self._apply_modality_dropout(self.metadata_encoder(batch["metadata"], batch.get("metadata_mask")))

        encoded["image"] = image
        encoded["lightcurve"] = lightcurve
        encoded["metadata"] = metadata
        return self.fusion_head(encoded)


def build_model(model_cfg: dict[str, Any], dataset_meta: dict[str, Any]) -> nn.Module:
    dim = int(model_cfg["hidden_dim"])
    dropout = float(model_cfg.get("dropout", 0.1))

    image_shape = dataset_meta["image_shape"]
    lightcurve_shape = dataset_meta["lightcurve_shape"]
    metadata_shape = dataset_meta["metadata_shape"]

    image_encoder = ImageSequenceEncoder(
        in_channels=int(image_shape[1]),
        embed_dim=dim,
        temporal_layers=int(model_cfg.get("image_temporal_layers", 2)),
        temporal_heads=int(model_cfg.get("image_temporal_heads", 4)),
        dropout=dropout,
        epoch_encoder=model_cfg.get("image_backbone", "convnext"),
        temporal_model=model_cfg.get("image_temporal_model", "transformer"),
    )
    lightcurve_encoder = LightCurveEncoder(
        in_dim=int(lightcurve_shape[1]),
        embed_dim=dim,
        model_type=model_cfg.get("lightcurve_encoder", "transformer"),
        depth=int(model_cfg.get("lightcurve_depth", 2)),
        heads=int(model_cfg.get("lightcurve_heads", 4)),
        dropout=dropout,
    )
    metadata_encoder = MetadataEncoder(
        in_dim=max(int(metadata_shape[0]), 1),
        embed_dim=dim,
        hidden_dim=int(model_cfg.get("metadata_hidden_dim", dim)),
        dropout=dropout,
    )

    fusion_name = model_cfg["fusion"]
    modalities = ["image", "lightcurve", "metadata"]

    if fusion_name == "concat":
        fusion_head = ConcatFusionHead(dim=dim, modalities=modalities, dropout=dropout)
    elif fusion_name == "gated":
        fusion_head = GatedFusionHead(dim=dim, modalities=modalities, dropout=dropout)
    elif fusion_name == "token_transformer":
        fusion_head = TokenFusionTransformerHead(
            dim=dim,
            modalities=modalities,
            depth=int(model_cfg.get("fusion_depth", 2)),
            heads=int(model_cfg.get("fusion_heads", 4)),
            dropout=dropout,
        )
    elif fusion_name == "cross_attention":
        fusion_head = CrossAttentionFusionHead(
            dim=dim,
            dropout=dropout,
            heads=int(model_cfg.get("fusion_heads", 4)),
        )
    elif fusion_name == "late":
        fusion_head = LateFusionHead(dim=dim, modalities=modalities, dropout=dropout)
    elif fusion_name == "perceiver_io":
        fusion_head = PerceiverIOFusionHead(
            dim=dim,
            modalities=modalities,
            num_latents=int(model_cfg.get("num_latents", 32)),
            depth=int(model_cfg.get("fusion_depth", 4)),
            heads=int(model_cfg.get("fusion_heads", 4)),
            dropout=dropout,
        )
    else:
        raise ValueError(f"Unknown fusion strategy: {fusion_name}")

    return MultimodalClassifier(
        image_encoder=image_encoder,
        lightcurve_encoder=lightcurve_encoder,
        metadata_encoder=metadata_encoder,
        fusion_head=fusion_head,
        modality_dropout=float(model_cfg.get("modality_dropout", 0.0)),
    )
