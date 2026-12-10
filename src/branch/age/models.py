"""Self-contained, checkpoint-signatured neural models for Branch.Age."""

from __future__ import annotations

from typing import Dict, List, Mapping

import torch
from torch import nn

from .config import ModelConfig


def _double_conv(in_channels: int, out_channels: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_channels, out_channels, 3, padding=1),
        nn.ReLU(inplace=True),
    )


class MatchedPlainUNetBody(nn.Module):
    """The checked legacy plain-U-Net body, generalized only for test width."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        channels: List[int] = [config.base_channels * (2**level) for level in range(config.depth)]
        encoders = []
        incoming = config.input_channels
        for outgoing in channels:
            encoders.append(_double_conv(incoming, outgoing))
            incoming = outgoing
        self.encoders = nn.ModuleList(encoders)
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = _double_conv(channels[-1], channels[-1] * 2)
        decoders = []
        current = channels[-1] * 2
        for skip_channels in reversed(channels):
            decoders.append(_double_conv(current + skip_channels, skip_channels))
            current = skip_channels
        self.decoders = nn.ModuleList(decoders)
        self.upsample = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=config.align_corners)
        self.output_channels = channels[0]
        self.input_channels = config.input_channels
        self.stride = 2**config.depth

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        if inputs.ndim != 4 or inputs.shape[1] != self.input_channels:
            raise ValueError(
                f"AGE model input must have shape [B,{self.input_channels},H,W], got {tuple(inputs.shape)}"
            )
        if inputs.shape[-2] % self.stride or inputs.shape[-1] % self.stride:
            raise ValueError(f"AGE model spatial dimensions must be divisible by {self.stride}")
        skips = []
        value = inputs
        for encoder in self.encoders:
            value = encoder(value)
            skips.append(value)
            value = self.pool(value)
        value = self.bottleneck(value)
        for decoder, skip in zip(self.decoders, reversed(skips)):
            value = self.upsample(value)
            if value.shape[-2:] != skip.shape[-2:]:
                value = nn.functional.interpolate(
                    value, size=skip.shape[-2:], mode="bilinear", align_corners=True
                )
            value = decoder(torch.cat((value, skip), dim=1))
        return value


class LegacyScalarUNet(nn.Module):
    """Plain linear-output U-Net matched to the packaged-oracle recipe."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.body = MatchedPlainUNetBody(config)
        self.output = nn.Conv2d(self.body.output_channels, 1, 1)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.output(self.body(inputs))


class AgeTwoHeadUNet(nn.Module):
    """Matched plain U-Net with separate support and capped-age logit heads."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.body = MatchedPlainUNetBody(config)
        self.support_head = nn.Conv2d(self.body.output_channels, 1, 1)
        self.age_head = nn.Conv2d(self.body.output_channels, config.age_classes, 1)

    def forward(self, inputs: torch.Tensor) -> Dict[str, torch.Tensor]:
        features = self.body(inputs)
        return {"support_logits": self.support_head(features), "age_logits": self.age_head(features)}


class _ResNetConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.block(inputs)


class _ResNetUpBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, up_in: int | None = None, up_out: int | None = None):
        super().__init__()
        up_in = in_channels if up_in is None else up_in
        up_out = out_channels if up_out is None else up_out
        self.upsample = nn.ConvTranspose2d(up_in, up_out, kernel_size=2, stride=2)
        self.conv = nn.Sequential(_ResNetConvBlock(in_channels, out_channels), _ResNetConvBlock(out_channels, out_channels))

    def forward(self, inputs: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        value = self.upsample(inputs)
        if value.shape[-2:] != skip.shape[-2:]:
            value = nn.functional.interpolate(value, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat((value, skip), dim=1))


class HistoricalResNet50Scalar(nn.Module):
    """Non-pretrained recorded weighted variant; not part of the initial campaign."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        from torchvision.models import resnet50

        encoder = resnet50(weights=None)
        self.input_channels = config.input_channels
        self.input_block = nn.Sequential(
            nn.Conv2d(config.input_channels, 64, 7, stride=2, padding=3, bias=False),
            encoder.bn1,
            encoder.relu,
        )
        self.input_pool = encoder.maxpool
        self.down_blocks = nn.ModuleList((encoder.layer1, encoder.layer2, encoder.layer3, encoder.layer4))
        self.bridge = nn.Sequential(_ResNetConvBlock(2048, 2048), _ResNetConvBlock(2048, 2048))
        self.up_blocks = nn.ModuleList(
            (
                _ResNetUpBlock(2048, 1024),
                _ResNetUpBlock(1024, 512),
                _ResNetUpBlock(512, 256),
                _ResNetUpBlock(192, 128, up_in=256, up_out=128),
                _ResNetUpBlock(64 + config.input_channels, 64, up_in=128, up_out=64),
            )
        )
        self.output = nn.Conv2d(64, 1, 1)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        if inputs.ndim != 4 or inputs.shape[1] != self.input_channels:
            raise ValueError("Historical ResNet AGE input signature mismatch")
        skips = {"layer_0": inputs}
        value = self.input_block(inputs)
        skips["layer_1"] = value
        value = self.input_pool(value)
        for index, block in enumerate(self.down_blocks, 2):
            value = block(value)
            if index != 5:
                skips[f"layer_{index}"] = value
        value = self.bridge(value)
        for index, block in enumerate(self.up_blocks, 1):
            value = block(value, skips[f"layer_{5-index}"])
        return self.output(value)


def build_model(config: ModelConfig) -> nn.Module:
    if config.architecture == "legacy_scalar_unet":
        return LegacyScalarUNet(config)
    if config.architecture == "age_two_head_unet":
        return AgeTwoHeadUNet(config)
    if config.architecture == "historical_resnet50_scalar":
        return HistoricalResNet50Scalar(config)
    raise ValueError(f"Unsupported Branch.Age architecture {config.architecture!r}")


def model_signature(config: ModelConfig) -> Dict[str, object]:
    signature: Dict[str, object] = {
        "architecture": config.architecture,
        "input_channels": config.input_channels,
        "head_kind": config.head_kind,
        "age_classes": config.age_classes,
        "base_channels": config.base_channels,
        "depth": config.depth,
        "activation": config.activation,
        "align_corners": config.align_corners,
        "pretrained": False,
        "returns_logits": True,
    }
    if config.head_kind == "scalar":
        signature["output"] = {"scalar": ["B", 1, "Y", "X"]}
    else:
        signature["output"] = {
            "support_logits": ["B", 1, "Y", "X"],
            "age_logits": ["B", config.age_classes, "Y", "X"],
        }
    return signature


def validate_model_output(output: object, config: ModelConfig, batch: int, rows: int, columns: int) -> Mapping[str, torch.Tensor]:
    if config.head_kind == "scalar":
        if isinstance(output, (list, tuple)) and len(output) == 1:
            output = output[0]
        if not isinstance(output, torch.Tensor) or tuple(output.shape) != (batch, 1, rows, columns):
            raise RuntimeError("Scalar AGE model must return [B,1,Y,X] logits")
        return {"scalar": output}
    if not isinstance(output, Mapping) or set(output) != {"support_logits", "age_logits"}:
        raise RuntimeError("Two-head AGE model must return support_logits and age_logits")
    support, age = output["support_logits"], output["age_logits"]
    if not isinstance(support, torch.Tensor) or tuple(support.shape) != (batch, 1, rows, columns):
        raise RuntimeError("AGE support head must return [B,1,Y,X]")
    if not isinstance(age, torch.Tensor) or tuple(age.shape) != (batch, 64, rows, columns):
        raise RuntimeError("AGE class head must return [B,64,Y,X]")
    return {"support_logits": support, "age_logits": age}
