"""RIFE 4.25, the network that draws the frame between two frames.

From Practical-RIFE (https://github.com/hzwer/Practical-RIFE), Copyright (c) 2021 hzwer, MIT License: see LICENSE in this
folder. Reduced to what running it needs, with the parameter names of rife_v4.25.safetensors.
"""

import torch
import torch.nn.functional as F
from torch import nn


def warp(image: torch.Tensor, flow: torch.Tensor) -> torch.Tensor:
    """image with every pixel taken from where flow points, in pixels."""
    height, width = image.shape[-2:]
    x = torch.linspace(-1, 1, width, device=flow.device) + flow[:, 0].float() * 2 / (width - 1)
    y = torch.linspace(-1, 1, height, device=flow.device)[:, None] + flow[:, 1].float() * 2 / (height - 1)
    grid = torch.stack([x, y], dim=-1)
    return F.grid_sample(image.float(), grid, mode="bilinear", padding_mode="border", align_corners=True).to(image.dtype)


def conv(inputs: int, outputs: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(inputs, outputs, 3, 2, 1), nn.LeakyReLU(0.2, True))


class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.cnn0 = nn.Conv2d(3, 16, 3, 2, 1)
        self.cnn1 = nn.Conv2d(16, 16, 3, 1, 1)
        self.cnn2 = nn.Conv2d(16, 16, 3, 1, 1)
        self.cnn3 = nn.ConvTranspose2d(16, 4, 4, 2, 1)

    def forward(self, x):
        for layer in (self.cnn0, self.cnn1, self.cnn2):
            x = F.leaky_relu(layer(x), 0.2)
        return self.cnn3(x)


class ResConv(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 3, 1, 1)
        self.beta = nn.Parameter(torch.ones(1, channels, 1, 1))

    def forward(self, x):
        return F.leaky_relu(self.conv(x) * self.beta + x, 0.2)


class Block(nn.Module):
    def __init__(self, inputs: int, channels: int):
        super().__init__()
        self.conv0 = nn.Sequential(conv(inputs, channels // 2), conv(channels // 2, channels))
        self.convblock = nn.Sequential(*(ResConv(channels) for _ in range(8)))
        self.lastconv = nn.Sequential(nn.ConvTranspose2d(channels, 4 * 13, 4, 2, 1), nn.PixelShuffle(2))

    def forward(self, x, flow, scale: int):
        x = F.interpolate(x, scale_factor=1 / scale, mode="bilinear")
        if flow is not None:
            x = torch.cat([x, F.interpolate(flow, scale_factor=1 / scale, mode="bilinear") / scale], 1)
        out = F.interpolate(self.lastconv(self.convblock(self.conv0(x))), scale_factor=scale, mode="bilinear")
        return out[:, :4] * scale, out[:, 4:5], out[:, 5:]


class RIFE(nn.Module):
    SCALES = (16, 8, 4, 2, 1)

    def __init__(self):
        super().__init__()
        self.encode = Head()
        self.blocks = nn.ModuleList(Block(15 if i == 0 else 28, c) for i, c in enumerate((192, 128, 96, 64, 32)))

    def forward(self, a: torch.Tensor, b: torch.Tensor, moment: float = 0.5) -> torch.Tensor:
        """The frame between a and b: [N, 3, H, W] in [0, 1], with H and W multiples of 64."""
        features_a, features_b = self.encode(a), self.encode(b)
        time = torch.full_like(a[:, :1], moment)
        flow, mask, features = self.blocks[0](torch.cat([a, b, features_a, features_b, time], 1), None, self.SCALES[0])
        for block, scale in zip(self.blocks[1:], self.SCALES[1:]):
            before, after = flow[:, :2], flow[:, 2:]
            x = torch.cat([warp(a, before), warp(b, after), warp(features_a, before), warp(features_b, after), time, mask, features], 1)
            change, mask, features = block(x, flow, scale)
            flow = flow + change
        mask = mask.sigmoid()
        return warp(a, flow[:, :2]) * mask + warp(b, flow[:, 2:]) * (1 - mask)
