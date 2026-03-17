import torch
import torch.nn as nn
from feature_blocks import ChannelResidualDenseBlock_out, SpatialResidualDenseBlock_out


class INVBlock(nn.Module):
    def __init__(
        self,
        subnet_constructor1=ChannelResidualDenseBlock_out,
        subnet_constructor2=SpatialResidualDenseBlock_out,
        clamp: float = 1.0,
        harr: bool = True,
        in_1: int = 3,
        in_2: int = 6,
    ):
        super().__init__()
        if harr:
            self.split_len1 = in_1 * 4
            self.split_len2 = (in_2 - in_1) * 4
        else:
            self.split_len1 = in_1
            self.split_len2 = in_2 - in_1

        self.clamp = clamp
        self.r = subnet_constructor2(self.split_len1, self.split_len2)
        self.y = subnet_constructor1(self.split_len1, self.split_len2)
        self.f = subnet_constructor2(self.split_len2, self.split_len1)

    def e(self, s: torch.Tensor) -> torch.Tensor:
        return torch.exp(self.clamp * 2 * (torch.sigmoid(s) - 0.5))

    def forward(self, x: torch.Tensor, rev: bool = False) -> torch.Tensor:
        x1 = x.narrow(1, 0, self.split_len1)
        x2 = x.narrow(1, self.split_len1, self.split_len2)

        if not rev:
            t2 = self.f(x2)
            y1 = x1 + t2
            s1, t1 = self.r(y1), self.y(y1)
            y2 = self.e(s1) * x2 + t1
        else:
            s1, t1 = self.r(x1), self.y(x1)
            y2 = (x2 - t1) / self.e(s1)
            t2 = self.f(y2)
            y1 = x1 - t2

        return torch.cat((y1, y2), 1)
