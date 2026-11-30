"""Segmentation networks."""

from __future__ import annotations

import segmentation_models_pytorch as smp
import torch
from segmentation_models_pytorch.base.modules import Conv2dReLU
from torch import nn


class DetailUnet(smp.Unet):
    """U-Net whose head also sees a shallow branch at full input resolution.

    The encoder halves the resolution in its first layer, which blurs 1-2 px
    structures such as `splice` before the decoder sees them. The branch keeps
    that detail and is joined to the decoder output before the head.
    """

    def __init__(self, detail_channels: int, **kwargs) -> None:
        """Build the U-Net and the branch.

        Args:
            detail_channels: Width of the branch.
            **kwargs: Passed to `smp.Unet`.
        """
        super().__init__(**kwargs)
        in_channels = kwargs.get("in_channels", 3)
        self.detail = nn.Sequential(
            Conv2dReLU(in_channels, detail_channels, 3, padding=1),
            Conv2dReLU(detail_channels, detail_channels, 3, padding=1),
            Conv2dReLU(detail_channels, detail_channels, 3, padding=1),
        )
        head = self.segmentation_head[0]
        self.segmentation_head[0] = nn.Conv2d(
            head.in_channels + detail_channels, head.out_channels, 3, padding=1
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return class logits at the input resolution."""
        decoded = self.decoder(self.encoder(x))
        return self.segmentation_head(torch.cat([decoded, self.detail(x)], dim=1))


def build_model(
    arch: str,
    encoder: str,
    encoder_weights: str | None,
    classes: int,
    detail: int = 0,
) -> nn.Module:
    """Build the segmentation network.

    Args:
        arch: smp architecture name, e.g. "unet". Ignored when `detail` > 0,
            which always builds a `DetailUnet`.
        encoder: smp encoder name.
        encoder_weights: Pretrained encoder weights, or None.
        classes: Number of output classes.
        detail: Width of the full-resolution branch; 0 for none.

    Returns:
        The network.
    """
    kwargs = {
        "encoder_name": encoder,
        "encoder_weights": encoder_weights,
        "in_channels": 3,
        "classes": classes,
    }
    if detail:
        return DetailUnet(detail, **kwargs)
    return smp.create_model(arch, **kwargs)
