import torch
import torch.nn as nn


class ChannelAttentionBlock(nn.Module):
    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        hidden = max(channels // reduction, 4)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(channels, hidden, 1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, 1, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.fc(self.pool(x))


class SpatialContextBlock(nn.Module):
    """Pure-convolution spatial context block."""

    def __init__(self, channels: int):
        super().__init__()
        self.dw = nn.Conv2d(channels, channels, 3, 1, 1, groups=channels, bias=False)
        self.pw = nn.Conv2d(channels, channels, 1, 1, 0, bias=True)
        self.act = nn.LeakyReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pw(self.act(self.dw(x)))


class ChannelResidualDenseBlock_out(nn.Module):
    def __init__(self, input_channels: int, output_channels: int, bias: bool = True):
        super().__init__()
        hidden = max(input_channels, 12)
        self.conv1 = nn.Conv2d(input_channels, hidden, 3, 1, 1, bias=bias)
        self.conv2 = nn.Conv2d(hidden, hidden, 3, 1, 1, bias=bias)
        self.ca = ChannelAttentionBlock(hidden)
        self.conv5 = nn.Conv2d(hidden, output_channels, 3, 1, 1, bias=bias)
        self.lrelu = nn.LeakyReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.lrelu(self.conv1(x))
        x = self.lrelu(self.conv2(x))
        x = self.ca(x)
        return self.conv5(x)


class SpatialResidualDenseBlock_out(nn.Module):
    def __init__(self, input_channels: int, output_channels: int, bias: bool = True):
        super().__init__()
        hidden = max(input_channels, 12)
        self.conv1 = nn.Conv2d(input_channels, hidden, 3, 1, 1, bias=bias)
        self.conv2 = nn.Conv2d(hidden, hidden, 3, 1, 1, bias=bias)
        self.context = SpatialContextBlock(hidden)
        self.conv5 = nn.Conv2d(hidden, output_channels, 3, 1, 1, bias=bias)
        self.lrelu = nn.LeakyReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.lrelu(self.conv1(x))
        x = self.lrelu(self.conv2(x))
        x = self.context(x)
        return self.conv5(x)
