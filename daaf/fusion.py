import torch
from torch import nn

from .drb import DRB
from .router import GROUPS, PATCH, Router

DROPOUT = 0.15
FIXED_ALPHA = {"fixed_rgb": 1.0, "fixed_ir": 0.0}
VARIANTS = ("daaf", "router", *FIXED_ALPHA, "residual", "context", "group1", "no_pool", "local")


class StaticAverage(nn.Module):
    def forward(self, rgb, ir):
        return 0.5 * (rgb + ir)


class DAAF(nn.Module):
    def __init__(self, channels, drb_ratio, variant="daaf"):
        super().__init__()
        self.drb = DRB(channels, drb_ratio)
        self.router = Router(
            channels, groups=1 if variant == "group1" else GROUPS, patch=1 if variant == "no_pool" else PATCH
        )
        if variant == "router":
            self.drb = None
        elif variant == "residual":
            self.drb.context = self.drb.conflict_filter = None
        elif variant == "context":
            self.drb.residual = None
        elif variant == "local":
            self.router.remove_global()
        elif variant in FIXED_ALPHA:
            self.router, self.fixed_alpha = None, FIXED_ALPHA[variant]

    def forward(self, rgb, ir, u=None):
        router_rgb, router_ir = rgb, ir
        if self.training:
            p = DROPOUT
            if u is None:
                u = torch.rand(len(rgb), 1, 1, 1, device=rgb.device)
            router_rgb = rgb * (u >= p / 2)
            router_ir = ir * ((u < p) | (u >= 1.5 * p))
        if self.router is None:
            alpha = torch.full_like(rgb, self.fixed_alpha)
        else:
            alpha = self.router(router_rgb, router_ir)
        if self.training:
            rgb = rgb * (u >= p)
            ir = ir * ((u < p) | (u >= 2 * p))
        anchor = (1 - alpha) * ir + alpha * rgb
        if self.drb is None:
            return anchor
        residual = (1 - alpha) * rgb + alpha * ir
        return anchor + self.drb(anchor, residual)


def build_fusion(name, channels, drb_ratio):
    if name == "sa":
        return StaticAverage()
    return DAAF(channels, drb_ratio, name)
