#!/usr/bin/env python3
"""PTQ-oriented ResNet18/FPN binary semantic model for leaf patches."""

from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F
from torchvision.models import ResNet18_Weights, resnet18


class ConvBnRelu(nn.Sequential):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3):
        super().__init__(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size,
                padding=kernel_size // 2,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )


class LeafResNet18FPN(nn.Module):
    """Standard-convolution residual encoder plus a compact FPN decoder.

    The graph avoids depthwise convolution, squeeze-excitation, hard-swish,
    and ReLU6.  This intentionally trades a modest parameter increase for a
    simpler Nash-M INT8 quantization surface.
    """

    def __init__(self, *, pretrained_backbone: bool = True) -> None:
        super().__init__()
        weights = ResNet18_Weights.DEFAULT if pretrained_backbone else None
        backbone = resnet18(weights=weights)
        self.conv1 = backbone.conv1
        self.bn1 = backbone.bn1
        self.relu = backbone.relu
        self.maxpool = backbone.maxpool
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4

        self.deep_projection = ConvBnRelu(512, 96, kernel_size=1)
        self.skip16_projection = ConvBnRelu(256, 48, kernel_size=1)
        self.decode16 = ConvBnRelu(144, 96)
        self.skip8_projection = ConvBnRelu(128, 32, kernel_size=1)
        self.decode8 = ConvBnRelu(128, 64)
        self.skip4_projection = ConvBnRelu(64, 24, kernel_size=1)
        self.decode4 = ConvBnRelu(88, 48)
        self.refine = ConvBnRelu(48, 24)
        self.classifier = nn.Conv2d(24, 2, kernel_size=1)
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
        value = self.relu(self.bn1(self.conv1(images)))
        value = self.maxpool(value)
        skip4 = self.layer1(value)
        skip8 = self.layer2(skip4)
        skip16 = self.layer3(skip8)
        deep = self.layer4(skip16)

        value = self.deep_projection(deep)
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
        value = self.classifier(self.refine(value))
        return F.interpolate(
            value, size=input_size, mode="bilinear", align_corners=False
        )

    def forward(self, images: torch.Tensor) -> dict[str, torch.Tensor]:
        return {"out": self.forward_logits(images)}


class LeafLogitsExport(nn.Module):
    def __init__(self, model: LeafResNet18FPN) -> None:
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
