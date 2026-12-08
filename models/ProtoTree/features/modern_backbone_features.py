"""
ImageNet-pretrained spatial feature backbones from torchvision (EfficientNet, ConvNeXt)
for ProtoTree. Exposes only the convolutional trunk (no global pool / classifier).
"""
from __future__ import annotations

import torch.nn as nn

try:
    from torchvision.models import (
        ConvNeXt_Tiny_Weights,
        EfficientNet_B0_Weights,
        convnext_tiny,
        efficientnet_b0,
    )
except ImportError:  # pragma: no cover
    convnext_tiny = None  # type: ignore
    efficientnet_b0 = None  # type: ignore
    ConvNeXt_Tiny_Weights = None  # type: ignore
    EfficientNet_B0_Weights = None  # type: ignore


class EfficientNetB0Features(nn.Module):
    """Last feature map before global average pooling (EfficientNet-B0)."""

    def __init__(self, pretrained: bool = True):
        super().__init__()
        if efficientnet_b0 is None:
            raise ImportError("torchvision.models.efficientnet_b0 is required")
        if pretrained and EfficientNet_B0_Weights is not None:
            w = EfficientNet_B0_Weights.IMAGENET1K_V1
            m = efficientnet_b0(weights=w)
        else:
            m = efficientnet_b0(weights=None)
        self.features = m.features

    def forward(self, x):
        return self.features(x)

    def __repr__(self) -> str:
        return "EFFICIENTNET_B0_FEATURES"


def efficientnet_b0_features(pretrained: bool = False, **kwargs):
    return EfficientNetB0Features(pretrained=pretrained)


class ConvNeXtTinyFeatures(nn.Module):
    """Last feature map before final norm / global pool (ConvNeXt-Tiny)."""

    def __init__(self, pretrained: bool = True):
        super().__init__()
        if convnext_tiny is None:
            raise ImportError("torchvision.models.convnext_tiny is required")
        if pretrained and ConvNeXt_Tiny_Weights is not None:
            w = ConvNeXt_Tiny_Weights.IMAGENET1K_V1
            m = convnext_tiny(weights=w)
        else:
            m = convnext_tiny(weights=None)
        self.features = m.features

    def forward(self, x):
        return self.features(x)

    def __repr__(self) -> str:
        return "CONVNEXT_TINY_FEATURES"


def convnext_tiny_features(pretrained: bool = False, **kwargs):
    return ConvNeXtTinyFeatures(pretrained=pretrained)
