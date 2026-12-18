"""Segmentation networks."""

from __future__ import annotations

import segmentation_models_pytorch as smp
import torch
import torch.nn.functional as F
from torch import nn


class LineBlock(nn.Module):
    """Oriented line filters, for thin defects such as cracks and gridlines.

    Each channel is filtered along four straight lines (0°, 45°, 90°, 135°),
    so a thin structure is followed along its length rather than seen only
    in a small square window. The four responses are mixed by a 1×1 conv,
    which starts at zero, so the block begins as the identity and leaves a
    pretrained network unchanged until training moves it.
    """

    def __init__(self, channels: int, length: int, square: bool = False) -> None:
        """Build the block.

        Args:
            channels: Feature channels in and out.
            length: Line length in pixels; odd.
            square: Use full length × length kernels instead of lines. A
                control: same block and parameters, but no line shape.
        """
        super().__init__()
        eye = torch.eye(length)
        row = torch.zeros(length, length)
        row[length // 2] = 1
        lines = torch.stack([row, eye, row.T, eye.flip(1)])  # 0°, 45°, 90°, 135°
        if square:
            lines = torch.ones_like(lines)
        self.register_buffer("lines", lines[:, None, None])
        self.weight = nn.Parameter(torch.randn(4, channels, 1, length, length) / length)
        self.fuse = nn.Conv2d(4 * channels, channels, 1)
        nn.init.zeros_(self.fuse.weight)
        nn.init.zeros_(self.fuse.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Add the oriented line responses to the input features."""
        pad, groups = self.weight.shape[-1] // 2, x.shape[1]
        out = [
            F.conv2d(x, w * line, padding=pad, groups=groups)
            for w, line in zip(self.weight, self.lines)
        ]
        return x + self.fuse(torch.cat(out, 1))


def build_model(
    arch: str,
    encoder: str,
    encoder_weights: str | None,
    classes: int,
    line_length: int = 0,
    line_square: bool = False,
) -> nn.Module:
    """Build the segmentation network.

    Args:
        arch: smp architecture name, e.g. "unet".
        encoder: smp encoder name.
        encoder_weights: Pretrained encoder weights, or None.
        classes: Number of output classes.
        line_length: Length of the oriented line filters put in front of the
            segmentation head, at full resolution. 0 leaves them out.
        line_square: Use square kernels instead of lines (a control).

    Returns:
        The network.
    """
    model = smp.create_model(
        arch,
        encoder_name=encoder,
        encoder_weights=encoder_weights,
        in_channels=3,
        classes=classes,
    )
    if line_length:
        head = model.segmentation_head
        head.insert(0, LineBlock(head[0].in_channels, line_length, line_square))
    return model
