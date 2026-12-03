"""1-D residual CNN for automatic modulation classification.

Paper Section III-B (fast path): "a compact 1-D residual CNN (ResNet-style,
~200k parameters) operating directly on 1024-sample IQ frames." The input is the
IQ frame arranged as 2 channels (I, Q) x N samples.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class ResidualBlock1D(nn.Module):
    def __init__(self, channels: int, kernel_size: int = 5):
        super().__init__()
        pad = kernel_size // 2
        self.conv1 = nn.Conv1d(channels, channels, kernel_size, padding=pad)
        self.bn1 = nn.BatchNorm1d(channels)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size, padding=pad)
        self.bn2 = nn.BatchNorm1d(channels)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.act(self.bn1(self.conv1(x)))
        x = self.bn2(self.conv2(x))
        return self.act(x + residual)


class ResNet1D(nn.Module):
    """Compact IQ ResNet (~200k params with the default width)."""

    def __init__(
        self,
        num_classes: int,
        in_channels: int = 2,
        width: int = 64,
        n_blocks: int = 4,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, width, kernel_size=7, padding=3),
            nn.BatchNorm1d(width),
            nn.ReLU(inplace=True),
        )
        stages = []
        for _ in range(n_blocks):
            stages.append(ResidualBlock1D(width))
            stages.append(nn.MaxPool1d(2))
        self.stages = nn.Sequential(*stages)
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(width, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, 2, n_samples)
        x = self.stem(x)
        x = self.stages(x)
        return self.head(x)


def build_model(num_classes: int, **kwargs) -> ResNet1D:
    return ResNet1D(num_classes=num_classes, **kwargs)


def iq_to_tensor(iq) -> torch.Tensor:
    """Convert a complex IQ frame to a (2, N) float tensor of [I; Q]."""
    import numpy as np

    iq = np.asarray(iq)
    stacked = np.stack([iq.real, iq.imag], axis=0).astype("float32")
    return torch.from_numpy(stacked)
