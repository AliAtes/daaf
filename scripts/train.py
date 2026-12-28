import argparse
import os
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from daaf.fusion import VARIANTS
from daaf.trainer import Trainer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", choices=("m3fd", "m3fd_random", "llvip"), required=True)
    parser.add_argument("--size", choices=tuple("nsmlx"), default="x")
    parser.add_argument("--fusion", choices=(*VARIANTS, "p4", "p5", "sa", "rgb", "ir"), default="daaf")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    os.chdir(ROOT)
    recipe = yaml.safe_load(Path(f"configs/train_{args.data}.yaml").read_text())
    block = {key: recipe.pop(key) for key in ("drb_ratio", "router_lr_mult", "drb_lr_mult")}
    project, name = ROOT / "runs" / args.data, f"{args.fusion}_{args.size}_seed{args.seed}"
    recipe.update(
        model=f"weights/yolo26{args.size}.pt",
        seed=args.seed,
        project=str(project),
        name=name,
        resume=str(project / name / "weights/last.pt") if args.resume else False,
    )
    Trainer(recipe, args.fusion, **block).train()


if __name__ == "__main__":
    main()
