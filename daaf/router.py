import math

import torch
from torch import nn
from torch.nn import functional as F

GROUPS = 16
PATCH = 4
ALPHA_INIT = 0.01


class Router(nn.Module):
    def __init__(self, channels, groups=GROUPS, patch=PATCH):
        super().__init__()
        self.groups, self.patch = groups, patch
        hidden = channels // 2
        self.local = nn.Sequential(
            nn.Conv2d(3 * channels, hidden, 1, bias=False),
            nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden, bias=False),
            nn.SiLU(),
            nn.Conv2d(hidden, groups, 1),
        )
        with torch.random.fork_rng(devices=[]):
            self.global_logit = nn.Conv2d(3 * channels, groups, 1)
        self.local[3].bias = None
        nn.init.zeros_(self.local[3].weight)
        nn.init.zeros_(self.global_logit.weight)
        nn.init.constant_(self.global_logit.bias, math.log(ALPHA_INIT / (1 - ALPHA_INIT)))

    def remove_global(self):
        self.local[3].bias = self.global_logit.bias
        self.global_logit = None

    def forward(self, rgb, ir):
        x = torch.cat((rgb, ir, rgb * ir), dim=1)
        if self.patch > 1:
            x = F.avg_pool2d(x, self.patch, self.patch, ceil_mode=True)
        if self.global_logit is not None:
            global_logit = self.global_logit(x.mean((2, 3), keepdim=True))

        project, depthwise, act, head = self.local
        a, b, c = (F.conv2d(s, w) for s, w in zip(x.chunk(3, 1), project.weight.chunk(3, 1)))
        logit = head(act(depthwise(torch.addcmul(a + b + c, a, b))))
        if self.global_logit is not None:
            logit = global_logit + (logit - logit.mean((2, 3), keepdim=True))

        if self.patch > 1:
            logit = F.interpolate(logit, size=rgb.shape[-2:], mode="nearest")
        if self.groups > 1:
            logit = logit.repeat_interleave(rgb.shape[1] // self.groups, dim=1)
        return logit.sigmoid().to(rgb.dtype)
