"""Equivalent Inception mean using one padded kernel, keeping all six parameters."""

import torch
from torch.nn import functional as F
from models.timesnet import TimesNet


class FusedMean(torch.nn.Module):
    def __init__(self, block):
        super().__init__()
        self.kernels = block.kernels

    def forward(self, x):
        r = len(self.kernels) - 1
        weights = [
            F.pad(conv.weight, (r - i,) * 4) for i, conv in enumerate(self.kernels)
        ]
        weight = torch.stack(weights).mean(0)
        bias = torch.stack([conv.bias for conv in self.kernels]).mean(0)
        out = F.conv2d(x.contiguous(), weight, bias, padding=r)
        if out.requires_grad:
            out.register_hook(lambda grad: grad.contiguous())
        return out


class MetalTimesNet(TimesNet):
    def build(self, cfg):
        net = super().build(cfg)
        for block in net.model:
            for i in [0, 2]:
                block.conv[i] = FusedMean(block.conv[i])
        return net
