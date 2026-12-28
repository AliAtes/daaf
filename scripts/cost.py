import argparse
import os
import sys
import time
from pathlib import Path

import torch
from torch.utils.flop_counter import FlopCounterMode
from ultralytics.nn.tasks import DetectionModel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from daaf.model import RGBIRDetector


def latency(model, x, warmup=50, runs=300):
    times = []
    for _ in range(warmup + runs):
        torch.cuda.synchronize()
        start = time.perf_counter()
        model(x)
        torch.cuda.synchronize()
        times.append(1000 * (time.perf_counter() - start))
    return sorted(times[warmup:])[runs // 2]


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", choices=tuple("nsmlx"), default="x")
    parser.add_argument("--nc", type=int, default=6)
    parser.add_argument("--drb-ratio", type=int, default=4)
    parser.add_argument("--height", type=int, default=640)
    parser.add_argument("--width", type=int, default=640)
    args = parser.parse_args()
    os.chdir(ROOT)
    print(f"{'model':8s}{'param (M)':>12s}{'GFLOPs':>10s}{'ms':>8s}")
    for fusion in ("single", "sa", "router", "daaf"):
        yolo = DetectionModel(f"yolo26{args.size}.yaml", nc=args.nc, verbose=False)
        model = yolo if fusion == "single" else RGBIRDetector(yolo, args.nc, fusion, args.drb_ratio)
        model = model.cuda().eval()
        x = torch.rand(1, 3 if fusion == "single" else 4, args.height, args.width, device="cuda")
        with FlopCounterMode(display=False) as counter:
            model(x)
        params = sum(p.numel() for p in model.parameters()) / 1e6
        ms = latency(model.half(), x.half())
        print(f"{fusion:8s}{params:12.3f}{counter.get_total_flops() / 1e9:10.2f}{ms:8.2f}")


if __name__ == "__main__":
    main()
