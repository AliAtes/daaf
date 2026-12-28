import copy

import torch
from torch import nn
from ultralytics.utils.loss import E2ELoss

from .fusion import build_fusion

FUSION_LEVELS = {"p4": (6, 4), "p5": (10, 6, 4)}


def set_classes(head, nc):
    for branches in (head.cv3, head.one2one_cv3):
        for branch in branches:
            old = branch[-1]
            branch[-1] = nn.Conv2d(old.in_channels, nc, 1)
            branch[-1].weight.data.copy_(old.weight.data[:nc])
            branch[-1].bias.data.copy_(old.bias.data[:nc])
    head.nc, head.no = nc, head.reg_max * 4 + nc


class RGBIRDetector(nn.Module):
    def __init__(self, yolo, nc, fusion="daaf", drb_ratio=4):
        super().__init__()
        layers = yolo.model
        last, *skips = FUSION_LEVELS.get(fusion, (4,))
        self.rgb_stem = copy.deepcopy(layers[: last + 1])
        self.ir_stem = copy.deepcopy(layers[: last + 1])
        self.fusion = build_fusion("daaf" if skips else fusion, layers[last].cv2.conv.out_channels, drb_ratio)
        self.skip_fusions = nn.ModuleDict({
            str(i): build_fusion("daaf", layers[i].cv2.conv.out_channels, drb_ratio) for i in skips
        })
        self.tail = copy.deepcopy(layers[last + 1 :])
        self.save = set(yolo.save)
        set_classes(self.tail[-1], nc)

        self.yaml = {"ch": 4, "channels": 4, "nc": nc}
        self.pt = True
        self.end2end = self.model[-1].end2end
        self.criterion = None

    @property
    def model(self):
        return self.tail

    @property
    def stride(self):
        return self.tail[-1].stride

    def _apply(self, fn):
        super()._apply(fn)
        head = self.tail[-1]
        head.stride, head.anchors, head.strides = fn(head.stride), fn(head.anchors), fn(head.strides)
        return self

    def forward(self, x, *args, **kwargs):
        if isinstance(x, dict):
            return self.loss(x)
        rgb, ir = x[:, :3], x[:, 3:].repeat(1, 3, 1, 1)
        outputs = [None] * len(self.rgb_stem)
        if self.skip_fusions:
            u = torch.rand(len(x), 1, 1, 1, device=x.device) if self.training else None
            for i, (rgb_layer, ir_layer) in enumerate(zip(self.rgb_stem, self.ir_stem)):
                rgb, ir = rgb_layer(rgb), ir_layer(ir)
                if str(i) in self.skip_fusions:
                    outputs[i] = self.skip_fusions[str(i)](rgb, ir, u=u)
            x = self.fusion(rgb, ir, u=u)
        else:
            x = self.fusion(self.rgb_stem(rgb), self.ir_stem(ir))
        outputs[-1] = x
        for layer in self.tail:
            if layer.f != -1:
                x = [x if i == -1 else outputs[i] for i in layer.f]
            x = layer(x)
            outputs.append(x if layer.i in self.save else None)
        return x

    def loss(self, batch, preds=None):
        if self.criterion is None:
            self.criterion = self.init_criterion()
        return self.criterion(self(batch["img"]) if preds is None else preds, batch)

    def init_criterion(self):
        return E2ELoss(self)

    def set_head_attr(self, **kwargs):
        vars(self.tail[-1]).update(kwargs)

    def fuse(self, verbose=True):
        return self
