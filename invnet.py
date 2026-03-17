import torch
import torch.nn as nn
from invblock import INVBlock


class InvNet(nn.Module):
    def __init__(self, num_blocks: int = 1):
        super().__init__()
        self.blocks = nn.ModuleList([INVBlock() for _ in range(num_blocks)])

    def forward(self, x: torch.Tensor, rev: bool = False) -> torch.Tensor:
        blocks = reversed(self.blocks) if rev else self.blocks
        out = x
        for block in blocks:
            out = block(out, rev=rev)
        return out
