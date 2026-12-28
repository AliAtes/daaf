import argparse
import json
import os
import sys
from itertools import count
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from daaf.trainer import evaluate_model

NEAR = (0.05, 0.025, 0.01, 0.005, 0.001)


def measure(model, data, rect, save_dir):
    total = dict.fromkeys(("n", "alpha", "conflict", "difference"), 0.0)
    near = dict.fromkeys(NEAR, 0)
    calls = count()

    def collect(router, inputs, alpha):
        if next(calls) == 0:
            return
        rgb, ir = (x.float() for x in inputs)
        distance = (alpha.float() - 0.5).abs()
        difference = (rgb - ir).abs()
        total["n"] += alpha.numel()
        total["alpha"] += alpha.double().sum().item()
        total["difference"] += difference.double().sum().item()
        total["conflict"] += (2 * distance * difference).double().sum().item()
        for limit in NEAR:
            near[limit] += (distance < limit).sum().item()

    handle = model.fusion.router.register_forward_hook(collect)
    result = evaluate_model(model, data, rect, save_dir)
    handle.remove()
    return {
        "AP": result["AP"],
        "alpha_mean": total["alpha"] / total["n"],
        "near_percent": {str(k): 100 * v / total["n"] for k, v in near.items()},
        "remaining_conflict": total["conflict"] / total["difference"],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, required=True)
    weights = parser.parse_args().weights.resolve()
    os.chdir(ROOT)
    ckpt = torch.load(weights, map_location="cpu", weights_only=False)
    recipe = ckpt["train_args"]
    result = measure(ckpt["model"].float(), recipe["data"], recipe["rect"], weights.parents[1] / "test")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
