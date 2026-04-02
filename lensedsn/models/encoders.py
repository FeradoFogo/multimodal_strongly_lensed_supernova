from __future__ import annotations

import torch
from torch import nn

from lensedsn.models.common import (
    ConvNeXtBlock2d,
    EncoderOutput,
    MLP,
    SinusoidalPositionalEncoding,
    ensure_bool_mask,
    masked_mean,
)


class EpochCNNEncoder(nn.Module):
    def __init__(self, in_channels: int, embed_dim: int = 128, variant: str = "convnext", dropout: float = 0.1):
        super().__init__()
        self.variant = variant

        if variant == "convnext":
            dims = [32, 64, embed_dim]
            self.stem = nn.Sequential(
                nn.Conv2d(in_channels, dims[0], kernel_size=4, stride=2, padding=1),
                nn.GELU(),
            )
            self.stage1 = nn.Sequential(
                ConvNeXtBlock2d(dims[0], drop=dropout),
                ConvNeXtBlock2d(dims[0], drop=dropout),
                nn.Conv2d(dims[0], dims[1], kernel_size=2, stride=2),
            )
            self.stage2 = nn.Sequential(
                ConvNeXtBlock2d(dims[1], drop=dropout),
                ConvNeXtBlock2d(dims[1], drop=dropout),
                nn.Conv2d(dims[1], dims[2], kernel_size=2, stride=2),
            )
            self.stage3 = nn.Sequential(
                ConvNeXtBlock2d(dims[2], drop=dropout),
                ConvNeXtBlock2d(dims[2], drop=dropout),
            )
            self.pool = nn.AdaptiveAvgPool2d(1)
            self.proj = nn.Identity()
        elif variant == "cnn":
            self.stem = nn.Sequential(
                nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
                nn.GELU(),
                nn.MaxPool2d(2),
                nn.Conv2d(32, 64, kernel_size=3, padding=1),
                nn.GELU(),
                nn.MaxPool2d(2),
                nn.Conv2d(64, embed_dim, kernel_size=3, padding=1),
                nn.GELU(),
            )
            self.stage1 = nn.Identity()
            self.stage2 = nn.Identity()
            self.stage3 = nn.Identity()
            self.pool = nn.AdaptiveAvgPool2d(1)
            self.proj = nn.Identity()
        else:
            raise ValueError(f"Unknown image encoder variant: {variant}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.pool(x).flatten(1)
        x = self.proj(x)
        return x


class ImageSequenceEncoder(nn.Module):
    def __init__(
        self,
        in_channels: int,
        embed_dim: int = 128,
        temporal_layers: int = 2,
        temporal_heads: int = 4,
        dropout: float = 0.1,
        epoch_encoder: str = "convnext",
        temporal_model: str = "transformer",
    ):
        super().__init__()
        self.epoch_encoder = EpochCNNEncoder(in_channels, embed_dim=embed_dim, variant=epoch_encoder, dropout=dropout)
        self.temporal_model = temporal_model
        self.pos = SinusoidalPositionalEncoding(embed_dim, max_len=1024)

        if temporal_model == "transformer":
            layer = nn.TransformerEncoderLayer(
                d_model=embed_dim,
                nhead=temporal_heads,
                dim_feedforward=4 * embed_dim,
                dropout=dropout,
                batch_first=True,
                norm_first=True,
            )
            self.temporal = nn.TransformerEncoder(layer, num_layers=temporal_layers)
        elif temporal_model == "gru":
            self.temporal = nn.GRU(
                input_size=embed_dim,
                hidden_size=embed_dim // 2,
                num_layers=temporal_layers,
                batch_first=True,
                bidirectional=True,
                dropout=dropout if temporal_layers > 1 else 0.0,
            )
        else:
            raise ValueError(f"Unknown temporal model: {temporal_model}")

    def forward(self, images: torch.Tensor, time_mask: torch.Tensor | None = None) -> EncoderOutput:
        b, t, c, h, w = images.shape
        x = images.view(b * t, c, h, w)
        token = self.epoch_encoder(x).view(b, t, -1)
        token = self.pos(token)

        bool_mask = ensure_bool_mask(time_mask)
        if self.temporal_model == "transformer":
            token = self.temporal(token, src_key_padding_mask=None if bool_mask is None else ~bool_mask)
        else:
            token, _ = self.temporal(token)

        pooled = masked_mean(token, bool_mask if bool_mask is not None else torch.ones(b, t, device=token.device, dtype=torch.bool))
        return EncoderOutput(tokens=token, pooled=pooled, mask=bool_mask if bool_mask is not None else torch.ones(b, t, device=token.device, dtype=torch.bool))


class TemporalConvBlock(nn.Module):
    def __init__(self, dim: int, kernel_size: int = 3, dropout: float = 0.1):
        super().__init__()
        pad = kernel_size // 2
        self.net = nn.Sequential(
            nn.Conv1d(dim, dim, kernel_size=kernel_size, padding=pad),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(dim, dim, kernel_size=kernel_size, padding=pad),
        )
        self.norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = x.transpose(1, 2)
        x = self.net(x).transpose(1, 2)
        return self.norm(x + residual)


class LightCurveEncoder(nn.Module):
    def __init__(
        self,
        in_dim: int,
        embed_dim: int = 128,
        model_type: str = "transformer",
        depth: int = 2,
        heads: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.model_type = model_type
        self.input_proj = nn.Sequential(
            nn.Linear(in_dim, embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim, embed_dim),
        )
        self.pos = SinusoidalPositionalEncoding(embed_dim, max_len=1024)

        if model_type == "transformer":
            layer = nn.TransformerEncoderLayer(
                d_model=embed_dim,
                nhead=heads,
                dim_feedforward=4 * embed_dim,
                dropout=dropout,
                batch_first=True,
                norm_first=True,
            )
            self.body = nn.TransformerEncoder(layer, num_layers=depth)
        elif model_type == "gru":
            self.body = nn.GRU(
                input_size=embed_dim,
                hidden_size=embed_dim // 2,
                num_layers=depth,
                batch_first=True,
                bidirectional=True,
                dropout=dropout if depth > 1 else 0.0,
            )
        elif model_type == "tcn":
            self.body = nn.Sequential(*[TemporalConvBlock(embed_dim, dropout=dropout) for _ in range(depth)])
        else:
            raise ValueError(f"Unknown lightcurve model type: {model_type}")

    def forward(self, lightcurve: torch.Tensor, time_mask: torch.Tensor | None = None) -> EncoderOutput:
        x = self.input_proj(lightcurve)
        x = self.pos(x)
        bool_mask = ensure_bool_mask(time_mask)

        if self.model_type == "transformer":
            x = self.body(x, src_key_padding_mask=None if bool_mask is None else ~bool_mask)
        elif self.model_type == "gru":
            x, _ = self.body(x)
        else:
            x = self.body(x)

        if bool_mask is None:
            bool_mask = torch.ones(x.shape[:2], device=x.device, dtype=torch.bool)
        pooled = masked_mean(x, bool_mask)
        return EncoderOutput(tokens=x, pooled=pooled, mask=bool_mask)


class MetadataEncoder(nn.Module):
    def __init__(self, in_dim: int, embed_dim: int = 128, hidden_dim: int = 128, dropout: float = 0.1):
        super().__init__()
        self.proj = MLP(in_dim, hidden_dim, embed_dim, dropout=dropout)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, metadata: torch.Tensor, metadata_mask: torch.Tensor | None = None) -> EncoderOutput:
        x = self.norm(self.proj(metadata)).unsqueeze(1)
        if metadata_mask is None:
            mask = torch.ones(x.shape[:2], device=x.device, dtype=torch.bool)
        else:
            valid = (metadata_mask > 0).any(dim=1, keepdim=True)
            mask = valid.to(dtype=torch.bool)
        pooled = x.squeeze(1)
        return EncoderOutput(tokens=x, pooled=pooled, mask=mask)
