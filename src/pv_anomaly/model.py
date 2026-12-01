"""Segmentation networks."""

from __future__ import annotations

import segmentation_models_pytorch as smp
import torch
from torch import nn


class StructureUnet(smp.Unet):
    """U-Net that predicts the cell layout first and defects from it.

    Many EL defects are defined by where they sit in the cell: a gridline
    interruption is a break in a gridline, a splice crosses the cell surface.
    A structure head predicts the layout (busbars, ribbons, cell surface, ...)
    from the decoder output, and the final head sees those probabilities next
    to the decoder features.
    """

    def __init__(self, **kwargs) -> None:
        """Build the U-Net and the structure head.

        Args:
            **kwargs: Passed to `smp.Unet`.
        """
        super().__init__(**kwargs)
        head = self.segmentation_head[0]
        self.structure_head = nn.Conv2d(
            head.in_channels, head.out_channels, 3, padding=1
        )
        self.segmentation_head[0] = nn.Conv2d(
            head.in_channels + head.out_channels, head.out_channels, 3, padding=1
        )

    def forward(
        self, x: torch.Tensor
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Return class logits, plus the structure logits while training."""
        decoded = self.decoder(self.encoder(x))
        structure = self.structure_head(decoded)
        logits = self.segmentation_head(
            torch.cat([decoded, structure.softmax(1)], dim=1)
        )
        return (logits, structure) if self.training else logits


def build_model(
    arch: str,
    encoder: str,
    encoder_weights: str | None,
    classes: int,
    structure: bool = False,
) -> nn.Module:
    """Build the segmentation network.

    Args:
        arch: smp architecture name, e.g. "unet". Ignored when `structure` is
            set, which always builds a `StructureUnet`.
        encoder: smp encoder name.
        encoder_weights: Pretrained encoder weights, or None.
        classes: Number of output classes.
        structure: Whether to predict the cell layout first.

    Returns:
        The network.
    """
    kwargs = {
        "encoder_name": encoder,
        "encoder_weights": encoder_weights,
        "in_channels": 3,
        "classes": classes,
    }
    if structure:
        return StructureUnet(**kwargs)
    return smp.create_model(arch, **kwargs)
