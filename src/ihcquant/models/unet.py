"""A small U-Net for three-class nuclear segmentation.

Why a U-Net rather than something larger or newer: the task is dense per-pixel
labelling of small, repetitive objects on datasets of a few hundred annotated tiles.
That is what U-Net was designed for, and the skip connections matter here for a
specific reason — deciding whether two touching nuclei are one object or two depends on
fine boundary detail that the encoder throws away and the skips give back.

Three classes rather than two: background, negative nucleus, positive nucleus. Doing
segmentation and positivity in one head keeps the readout consistent — a pixel cannot
be called a nucleus by one model and negative by another — and it lets the network use
the counterstain, since a DAB-positive nucleus also takes less haematoxylin.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


def conv_block(in_channels: int, out_channels: int) -> nn.Sequential:
    """Two 3x3 convolutions with batch norm, the standard U-Net unit."""
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
    )


@dataclass
class UNetConfig:
    """Architecture settings.

    Attributes:
        in_channels: 3 for RGB.
        n_classes: 3 (background, negative, positive).
        base_channels: width of the first level; each level doubles it. 16 keeps the
            model at roughly 0.5M parameters, which trains on a CPU in minutes.
        depth: number of downsampling steps.
    """

    in_channels: int = 3
    n_classes: int = 3
    base_channels: int = 16
    depth: int = 3


class UNet(nn.Module):
    """Encoder, bottleneck, decoder with skip connections."""

    def __init__(self, config: UNetConfig | None = None) -> None:
        super().__init__()
        self.config = config or UNetConfig()
        channels = [self.config.base_channels * 2**i for i in range(self.config.depth)]

        self.encoders = nn.ModuleList()
        previous = self.config.in_channels
        for width in channels:
            self.encoders.append(conv_block(previous, width))
            previous = width

        self.bottleneck = conv_block(previous, previous * 2)
        previous *= 2

        self.ups = nn.ModuleList()
        self.decoders = nn.ModuleList()
        for width in reversed(channels):
            self.ups.append(nn.ConvTranspose2d(previous, width, 2, stride=2))
            self.decoders.append(conv_block(width * 2, width))
            previous = width

        self.head = nn.Conv2d(previous, self.config.n_classes, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return class logits with the same height and width as the input."""
        skips: list[torch.Tensor] = []
        for encoder in self.encoders:
            x = encoder(x)
            skips.append(x)
            x = F.max_pool2d(x, 2)

        x = self.bottleneck(x)

        for up, decoder, skip in zip(self.ups, self.decoders, reversed(skips), strict=True):
            x = up(x)
            if x.shape[-2:] != skip.shape[-2:]:  # odd input sizes
                x = F.interpolate(x, size=skip.shape[-2:], mode="nearest")
            x = decoder(torch.cat([skip, x], dim=1))

        return self.head(x)

    @property
    def n_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())
