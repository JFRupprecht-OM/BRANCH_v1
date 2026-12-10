"""Self-contained neural models for Branch.Bud."""

from __future__ import annotations

from typing import Dict, List

import torch
from torch import nn

from .config import ModelConfig


def _group_count(channels: int, requested: int) -> int:
    groups = min(channels, requested)
    while channels % groups:
        groups -= 1
    return groups


def _activation(name: str) -> nn.Module:
    return nn.ReLU(inplace=True) if name == "relu" else nn.SiLU(inplace=True)


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, groups: int, activation: str):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.GroupNorm(_group_count(out_channels, groups), out_channels),
            _activation(activation),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.GroupNorm(_group_count(out_channels, groups), out_channels),
            _activation(activation),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.block(inputs)


class DecoderBlock(nn.Module):
    def __init__(self, in_channels: int, skip_channels: int, out_channels: int, groups: int, activation: str):
        super().__init__()
        self.reduce = nn.Conv2d(in_channels, out_channels, 1)
        self.conv = ConvBlock(out_channels + skip_channels, out_channels, groups, activation)

    def forward(self, inputs: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        inputs = nn.functional.interpolate(inputs, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat((self.reduce(inputs), skip), dim=1))


class BudUNet(nn.Module):
    """A small two-channel U-Net returning one dense logit plane."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        channels: List[int] = [config.base_channels * (2 ** level) for level in range(config.depth)]
        encoders = []
        in_channels = config.input_channels
        for out_channels in channels:
            encoders.append(ConvBlock(in_channels, out_channels, config.group_norm_groups, config.activation))
            in_channels = out_channels
        self.encoders = nn.ModuleList(encoders)
        self.pool = nn.MaxPool2d(2)
        bottleneck_channels = channels[-1] * 2
        self.bottleneck = ConvBlock(channels[-1], bottleneck_channels, config.group_norm_groups, config.activation)
        decoders = []
        current = bottleneck_channels
        for skip_channels in reversed(channels):
            decoders.append(
                DecoderBlock(current, skip_channels, skip_channels, config.group_norm_groups, config.activation)
            )
            current = skip_channels
        self.decoders = nn.ModuleList(decoders)
        self.output = nn.Conv2d(channels[0], config.output_channels, 1)
        self.input_channels = config.input_channels
        self.output_channels = config.output_channels
        self.stride = 2 ** config.depth

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        if inputs.ndim != 4 or inputs.shape[1] != self.input_channels:
            raise ValueError(
                f"BudUNet input must have shape [B,{self.input_channels},H,W], got {tuple(inputs.shape)}"
            )
        skips = []
        value = inputs
        for encoder in self.encoders:
            value = encoder(value)
            skips.append(value)
            value = self.pool(value)
        value = self.bottleneck(value)
        for decoder, skip in zip(self.decoders, reversed(skips)):
            value = decoder(value, skip)
        return self.output(value)


def build_model(config: ModelConfig) -> BudUNet:
    if config.architecture != "bud_unet":
        raise ValueError(f"Unsupported Branch.Bud model architecture {config.architecture!r}")
    return BudUNet(config)


def model_signature(config: ModelConfig) -> Dict[str, object]:
    return {
        "architecture": config.architecture,
        "input_channels": config.input_channels,
        "output_channels": config.output_channels,
        "base_channels": config.base_channels,
        "depth": config.depth,
        "group_norm_groups": config.group_norm_groups,
        "activation": config.activation,
        "returns_logits": True,
    }
