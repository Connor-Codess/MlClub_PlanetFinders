"""The transformer classifier.

    input (B, 3, L)  flux, centroid, background; L ~ 11,300 cadences of 200 s
      -> ConvEmbedding: two strided 1D convolutions          (B, T, d_model), T ~ L / 8 ~ 1,400
      -> + sinusoidal positional encoding
      -> TransformerEncoder: n_layers x (self-attention + feed-forward)
      -> average over the T tokens                            (B, d_model)
      -> linear layer                                          (B,) one logit; sigmoid = P(planet)

This follows the paper's architecture (two conv layers for embedding, positional encoding,
a 4-layer / 4-head encoder, average pooling, a linear layer with sigmoid output). The one change is
the stride of the conv layers: the paper used 1,000 points of 30-minute data, while our inputs are
~11,300 points of 200 s data, and attention cost grows with the square of the sequence length.
"""
from __future__ import annotations

import math

import torch
from torch import nn


class ConvEmbedding(nn.Module):
    """Two 1D convolutions that turn raw cadences into d_model-dimensional tokens.

    With kernels (9, 5) and strides (4, 2), each output token summarizes 8 cadences (~27 min) and
    sees 25 cadences (~83 min) of the full-resolution input. The filters are learned, so unlike
    binning they can keep the shape of a dip, not just its average.
    """

    def __init__(self, in_channels: int, d_model: int, kernels=(9, 5), strides=(4, 2)):
        super().__init__()
        layers, channels = [], in_channels
        for i, (k, s) in enumerate(zip(kernels, strides)):
            out = d_model if i == len(kernels) - 1 else d_model // 2
            layers += [nn.Conv1d(channels, out, kernel_size=k, stride=s, padding=k // 2), nn.GELU()]
            channels = out
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).transpose(1, 2)


class SinusoidalPositionalEncoding(nn.Module):
    """Adds fixed sine/cosine position signals so the encoder knows where each token is in time."""

    def __init__(self, d_model: int, max_len: int = 16384):
        super().__init__()
        position = torch.arange(max_len).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(position * div)
        pe[:, 1::2] = torch.cos(position * div)
        self.register_buffer("pe", pe, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[: x.size(1)].to(x.dtype)


class PlanetTransformer(nn.Module):
    def __init__(self, in_channels: int = 3, d_model: int = 512, n_layers: int = 4, n_heads: int = 4,
                 ff_dim: int = 2048, dropout: float = 0.1, conv_kernels=(9, 5), conv_strides=(4, 2)):
        super().__init__()
        self.embed = ConvEmbedding(in_channels, d_model, conv_kernels, conv_strides)
        self.position = SinusoidalPositionalEncoding(d_model)
        self.dropout = nn.Dropout(dropout)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, dim_feedforward=ff_dim, dropout=dropout,
                                           activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, 3, L). Returns one logit per light curve, shape (B,)."""
        h = self.dropout(self.position(self.embed(x)))
        h = self.norm(self.encoder(h))
        return self.head(h.mean(dim=1)).squeeze(-1)

    @classmethod
    def from_config(cls, cfg) -> "PlanetTransformer":
        return cls(d_model=cfg.d_model, n_layers=cfg.n_layers, n_heads=cfg.n_heads, ff_dim=cfg.ff_dim,
                   dropout=cfg.dropout, conv_kernels=tuple(cfg.conv_kernels),
                   conv_strides=tuple(cfg.conv_strides))


def token_count(length: int, kernels=(9, 5), strides=(4, 2)) -> int:
    """Number of tokens the transformer sees for an input of `length` cadences."""
    for k, s in zip(kernels, strides):
        length = (length + 2 * (k // 2) - k) // s + 1
    return length
