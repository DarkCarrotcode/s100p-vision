#!/usr/bin/env python3
"""Quantization-friendly MobileNetV2/FPN binary semantic model."""

from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F
from torchvision.models import MobileNet_V2_Weights, mobilenet_v2


class ConvBnRelu(nn.Sequential):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3):
        padding = kernel_size // 2
        super().__init__(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size,
                padding=padding,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )


class LeafMobileNetV2FPN(nn.Module):
    """MobileNetV2 encoder with a small Conv/ReLU top-down decoder.

    The graph intentionally avoids squeeze-excitation and hard-swish.  Every
    learned decoder operation is a standard convolution, batch normalization,
    or ReLU; spatial fusion uses fixed-shape bilinear resize and concatenation.
    """

    def __init__(self, *, pretrained_backbone: bool = True) -> None:
        super().__init__()
        weights = MobileNet_V2_Weights.DEFAULT if pretrained_backbone else None
        backbone = mobilenet_v2(weights=weights)
        self.features = backbone.features
        self.deep_projection = ConvBnRelu(1280, 96, kernel_size=1)
        self.skip16_projection = ConvBnRelu(96, 32, kernel_size=1)
        self.decode16 = ConvBnRelu(128, 64)
        self.skip8_projection = ConvBnRelu(32, 24, kernel_size=1)
        self.decode8 = ConvBnRelu(88, 48)
        self.skip4_projection = ConvBnRelu(24, 16, kernel_size=1)
        self.decode4 = ConvBnRelu(64, 32)
        self.refine = ConvBnRelu(32, 16)
        self.classifier = nn.Conv2d(16, 2, kernel_size=1)
        self._initialize_decoder()

    def _initialize_decoder(self) -> None:
        modules = (
            self.deep_projection,
            self.skip16_projection,
            self.decode16,
            self.skip8_projection,
            self.decode8,
            self.skip4_projection,
            self.decode4,
            self.refine,
            self.classifier,
        )
        for module in modules:
            for layer in module.modules():
                if isinstance(layer, nn.Conv2d):
                    nn.init.kaiming_normal_(layer.weight, mode="fan_out")
                    if layer.bias is not None:
                        nn.init.zeros_(layer.bias)
                elif isinstance(layer, nn.BatchNorm2d):
                    nn.init.ones_(layer.weight)
                    nn.init.zeros_(layer.bias)

    def forward_logits(self, images: torch.Tensor) -> torch.Tensor:
        input_size = images.shape[-2:]
        skip4 = None
        skip8 = None
        skip16 = None
        value = images
        for index, layer in enumerate(self.features):
            value = layer(value)
            if index == 3:
                skip4 = value
            elif index == 6:
                skip8 = value
            elif index == 13:
                skip16 = value
        if skip4 is None or skip8 is None or skip16 is None:
            raise RuntimeError("MobileNetV2 feature taps were not produced")
        value = self.deep_projection(value)
        value = F.interpolate(
            value, size=skip16.shape[-2:], mode="bilinear", align_corners=False
        )
        value = self.decode16(
            torch.cat((value, self.skip16_projection(skip16)), dim=1)
        )
        value = F.interpolate(
            value, size=skip8.shape[-2:], mode="bilinear", align_corners=False
        )
        value = self.decode8(
            torch.cat((value, self.skip8_projection(skip8)), dim=1)
        )
        value = F.interpolate(
            value, size=skip4.shape[-2:], mode="bilinear", align_corners=False
        )
        value = self.decode4(
            torch.cat((value, self.skip4_projection(skip4)), dim=1)
        )
        value = self.refine(value)
        value = self.classifier(value)
        return F.interpolate(
            value, size=input_size, mode="bilinear", align_corners=False
        )

    def forward(self, images: torch.Tensor) -> dict[str, torch.Tensor]:
        return {"out": self.forward_logits(images)}


class LeafLogitsExport(nn.Module):
    def __init__(self, model: LeafMobileNetV2FPN) -> None:
        super().__init__()
        self.model = model
        self.register_buffer(
            "mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        )

    def forward(self, rgb_zero_to_one: torch.Tensor) -> torch.Tensor:
        normalized = (rgb_zero_to_one - self.mean) / self.std
        return self.model.forward_logits(normalized)
