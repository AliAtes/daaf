import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from daaf.trainer import evaluate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--light", action="store_true", help="Also evaluate the dark, mid and light groups of M3FD.")
    args = parser.parse_args()
    weights = args.weights.resolve()
    os.chdir(ROOT)
    out = weights.parents[1] / "test"
    results = {"all": evaluate(weights, out, args.split)}
    if args.light:
        split = json.loads(Path("configs/m3fd_gcb_split.json").read_text())
        for light in ("dark", "mid", "light"):
            images = out / f"{light}.txt"
            images.write_text(
                "\n".join(
                    str(ROOT / f"datasets/m3fd_gcb/visible/{args.split}/{image_id}.png")
                    for image_id, info in split.items()
                    if info["split"] == args.split and info["light"] == light
                )
            )
            results[light] = evaluate(weights, out, args.split, str(images))
    print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
