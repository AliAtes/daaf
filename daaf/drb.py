import torch
from torch import nn


def branch(in_channels, hidden, out_channels):
    layers = nn.Sequential(
        nn.Conv2d(in_channels, hidden, 1, bias=False),
        nn.BatchNorm2d(hidden, eps=1e-3, momentum=0.03),
        nn.SiLU(inplace=True),
        nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden, bias=False),
        nn.BatchNorm2d(hidden, eps=1e-3, momentum=0.03),
        nn.SiLU(inplace=True),
        nn.Conv2d(hidden, out_channels, 1, bias=False),
    )
    nn.init.zeros_(layers[-1].weight)
    return layers


class DRB(nn.Module):
    def __init__(self, channels, ratio):
        super().__init__()
        hidden = channels // ratio
        self.residual = branch(channels, hidden, channels)
        self.context = branch(3 * channels, hidden, channels)
        self.conflict_filter = nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False)
        nn.init.constant_(self.conflict_filter.weight, 1 / 9)

    def forward(self, anchor, residual):
        if self.context is None:
            return self.residual(residual)
        conflict = (residual - anchor).abs()
        context = self.context(torch.cat((residual * anchor, conflict, self.conflict_filter(conflict)), dim=1))
        return context if self.residual is None else self.residual(residual) + context
