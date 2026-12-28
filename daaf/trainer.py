import copy
import json
import re

import torch
from ultralytics.data import build as data_build
from ultralytics.models.yolo.detect import DetectionTrainer, DetectionValidator
from ultralytics.utils.torch_utils import strip_optimizer

from .dataset import build_dataset
from .model import RGBIRDetector, set_classes
from .resume import ExactResume


class Trainer(ExactResume, DetectionTrainer):
    def __init__(self, overrides, fusion, drb_ratio, router_lr_mult, drb_lr_mult):
        self.fusion, self.drb_ratio = fusion, drb_ratio
        self.lr_mult = {"router": router_lr_mult, "drb": drb_lr_mult}
        self.modality = fusion if fusion in ("rgb", "ir") else "pair"
        super().__init__(overrides=overrides)
        torch.use_deterministic_algorithms(True)
        data_build.RANK = self.args.seed - 1
        self.add_callback("on_train_start", Trainer.restore_streams)
        self.add_callback("on_train_epoch_start", Trainer.keep_batch_size)

    def keep_batch_size(self):
        self._oom_retries = 99

    def get_model(self, cfg=None, weights=None, verbose=True):
        if self.modality != "pair":
            model = super().get_model(cfg, weights, verbose)
            head, coco_head = model.model[-1], weights.model[-1]
            head.cv3, head.one2one_cv3 = copy.deepcopy(coco_head.cv3), copy.deepcopy(coco_head.one2one_cv3)
            set_classes(head, self.data["nc"])
        elif isinstance(weights, RGBIRDetector):
            model = weights
        else:
            model = RGBIRDetector(weights, self.data["nc"], self.fusion, self.drb_ratio)
        model.modality = self.modality
        return model.requires_grad_(True)

    def build_dataset(self, img_path, mode="train", batch=None):
        return build_dataset(img_path, self.args, self.data, self.modality, mode == "train", batch, self.args.rect)

    def build_optimizer(self, model, *args, **kwargs):
        optimizer = super().build_optimizer(model, *args, **kwargs)
        mults = {}
        for name, param in model.named_parameters():
            part = re.match(r"(?:fusion|skip_fusions\.\d+)\.(router|drb)\.", name)
            if part and self.lr_mult[part[1]] != 1:
                mults[id(param)] = self.lr_mult[part[1]]
        for group in list(optimizer.param_groups):
            for mult in set(mults.values()):
                params = [p for p in group["params"] if mults.get(id(p)) == mult]
                if params:
                    optimizer.param_groups.append({**group, "params": params, "lr": group["lr"] * mult})
            group["params"] = [p for p in group["params"] if id(p) not in mults]
        return optimizer

    def final_eval(self):
        strip_optimizer(self.best)
        self.last.unlink()
        result = evaluate(self.best, self.save_dir / "test")
        (self.save_dir / "test.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))


class Validator(DetectionValidator):
    modality, rect_recipe, images = "pair", False, None

    def build_dataset(self, img_path, mode="val", batch=None):
        return build_dataset(
            self.images or img_path, self.args, self.data, self.modality, False, batch, self.rect_recipe
        )


def evaluate(weights, save_dir, split="test", images=None):
    ckpt = torch.load(weights, map_location="cpu", weights_only=False)
    recipe = ckpt["train_args"]
    return evaluate_model(ckpt["model"].float(), recipe["data"], recipe["rect"], save_dir, split, images)


def evaluate_model(model, data, rect, save_dir, split="test", images=None):
    validator = Validator(
        args=dict(data=str(data), split=split, imgsz=640, batch=48, device=0, half=True, plots=False, workers=8),
        save_dir=save_dir,
    )
    validator.modality, validator.rect_recipe, validator.images = model.modality, rect, images
    stats = validator(model=model)
    box = validator.metrics.box
    return {
        "AP": 100 * stats["metrics/mAP50-95(B)"],
        "AP50": 100 * stats["metrics/mAP50(B)"],
        "class_AP": {model.names[c]: 100 * box.maps[c] for c in box.ap_class_index},
    }
