"""SEG neural models conservatively adapted from ``reference/unet_segmentation``."""

from __future__ import annotations

import torch
from torch import nn


def _double_conv(in_channels: int, out_channels: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_channels, out_channels, 3, padding=1),
        nn.ReLU(inplace=True),
    )


class UNet(nn.Module):
    """The four-level U-Net used by the reference implementation."""

    def __init__(self, n_inputs: int = 1, n_outputs: int = 1, sigmoid: bool = False):
        super().__init__()
        self.n_inputs = n_inputs
        self.n_outputs = n_outputs
        self.sigmoid = sigmoid
        self.dconv_down1 = _double_conv(n_inputs, 64)
        self.dconv_down2 = _double_conv(64, 128)
        self.dconv_down3 = _double_conv(128, 256)
        self.dconv_down4 = _double_conv(256, 512)
        self.maxpool = nn.MaxPool2d(2)
        self.upsample = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
        self.dconv_up3 = _double_conv(768, 256)
        self.dconv_up2 = _double_conv(384, 128)
        self.dconv_up1 = _double_conv(192, 64)
        self.conv_last = nn.Conv2d(64, n_outputs, 1)
        self.sigmoid_layer = nn.Sigmoid()

    def forward(self, x: torch.Tensor):
        conv1 = self.dconv_down1(x)
        conv2 = self.dconv_down2(self.maxpool(conv1))
        conv3 = self.dconv_down3(self.maxpool(conv2))
        x = self.dconv_down4(self.maxpool(conv3))
        x = self.dconv_up3(torch.cat([self.upsample(x), conv3], dim=1))
        x = self.dconv_up2(torch.cat([self.upsample(x), conv2], dim=1))
        x = self.dconv_up1(torch.cat([self.upsample(x), conv1], dim=1))
        out = self.conv_last(x)
        if self.sigmoid:
            out = self.sigmoid_layer(out)
        return [out]


class _ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class _Bridge(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.block = nn.Sequential(_ConvBlock(in_channels, out_channels), _ConvBlock(out_channels, out_channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class _ResNetUpBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        up_conv_in_channels: int = None,
        up_conv_out_channels: int = None,
    ):
        super().__init__()
        up_conv_in_channels = in_channels if up_conv_in_channels is None else up_conv_in_channels
        up_conv_out_channels = out_channels if up_conv_out_channels is None else up_conv_out_channels
        self.upsample = nn.ConvTranspose2d(up_conv_in_channels, up_conv_out_channels, 2, stride=2)
        self.conv1 = _ConvBlock(in_channels, out_channels)
        self.conv2 = _ConvBlock(out_channels, out_channels)

    def forward(self, up_x: torch.Tensor, down_x: torch.Tensor) -> torch.Tensor:
        x = torch.cat([self.upsample(up_x), down_x], dim=1)
        return self.conv2(self.conv1(x))


class UNetWithResnet50Encoder(nn.Module):
    """Reference ResNet-50 encoder U-Net; torchvision is imported on construction."""

    DEPTH = 6

    def __init__(self, n_inputs: int = 1, n_outputs: int = 1, sigmoid: bool = False):
        super().__init__()
        try:
            from torchvision.models import resnet50
        except (ImportError, RuntimeError) as exc:
            raise RuntimeError(
                "The ResNet SEG model requires a torchvision build compatible with the installed PyTorch."
            ) from exc
        try:
            encoder = resnet50(weights=None)
        except TypeError:  # torchvision before the weights API
            encoder = resnet50(pretrained=False)
        self.n_inputs = n_inputs
        self.n_outputs = n_outputs
        self.sigmoid = sigmoid
        children = list(encoder.children())
        self.input_block = nn.Sequential(
            nn.Conv2d(n_inputs, 64, 7, stride=2, padding=3, bias=False),
            *children[1:3],
        )
        self.input_pool = children[3]
        self.down_blocks = nn.ModuleList(block for block in children if isinstance(block, nn.Sequential))
        self.bridge = _Bridge(2048, 2048)
        self.up_blocks = nn.ModuleList(
            [
                _ResNetUpBlock(2048, 1024),
                _ResNetUpBlock(1024, 512),
                _ResNetUpBlock(512, 256),
                _ResNetUpBlock(192, 128, 256, 128),
                _ResNetUpBlock(64 + n_inputs, 64, 128, 64),
            ]
        )
        self.out = nn.Conv2d(64, n_outputs, 1)
        self.sigmoid_layer = nn.Sigmoid()

    def forward(self, x: torch.Tensor, with_output_feature_map: bool = False):
        pre_pools = {"layer_0": x}
        x = self.input_block(x)
        pre_pools["layer_1"] = x
        x = self.input_pool(x)
        for index, block in enumerate(self.down_blocks, 2):
            x = block(x)
            if index != self.DEPTH - 1:
                pre_pools[f"layer_{index}"] = x
        x = self.bridge(x)
        for index, block in enumerate(self.up_blocks, 1):
            x = block(x, pre_pools[f"layer_{self.DEPTH - 1 - index}"])
        features = x
        x = self.out(x)
        if self.sigmoid:
            x = self.sigmoid_layer(x)
        return (x, features) if with_output_feature_map else [x]


def create_model(
    model_choice: str = "resnet",
    n_inputs: int = 1,
    n_outputs: int = 1,
    sigmoid: bool = True,
    window_size: int = None,
) -> nn.Module:
    """Create one of the SEG architectures supported by the approved stage."""
    del window_size  # retained for checkpoint signature compatibility
    if model_choice == "unet":
        return UNet(n_inputs=n_inputs, n_outputs=n_outputs, sigmoid=sigmoid)
    if model_choice == "resnet":
        return UNetWithResnet50Encoder(n_inputs=n_inputs, n_outputs=n_outputs, sigmoid=sigmoid)
    raise ValueError(f"Unsupported SEG model {model_choice!r}; choose 'unet' or 'resnet'")
