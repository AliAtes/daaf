import argparse
import json
import os
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ("People", "Car", "Bus", "Motorcycle", "Lamp", "Truck")


def voc_to_yolo(xml_path, classes):
    root = ET.parse(xml_path).getroot()
    w, h = float(root.findtext("size/width")), float(root.findtext("size/height"))
    lines = []
    for obj in root.findall("object"):
        name = obj.findtext("name").strip()
        if name not in classes:
            continue
        x1, y1, x2, y2 = (
            max(0.0, min(float(obj.findtext(f"bndbox/{key}")), limit - 1))
            for key, limit in (("xmin", w), ("ymin", h), ("xmax", w), ("ymax", h))
        )
        if x2 <= x1 or y2 <= y1:
            continue
        box = ((x1 + x2) / 2 / w, (y1 + y2) / 2 / h, (x2 - x1) / w, (y2 - y1) / h)
        lines.append(" ".join([str(classes.index(name)), *(f"{v:.6f}" for v in box)]) + "\n")
    return "".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--split", choices=("gcb", "random"), default="gcb")
    args = parser.parse_args()
    split_file = ROOT / f"configs/m3fd_{args.split}_split.json"
    out = ROOT / f"datasets/m3fd_{args.split}"
    for image_id, info in json.loads(split_file.read_text()).items():
        label = voc_to_yolo(args.raw / "Annotation" / f"{image_id}.xml", CLASSES)
        for source, modality in (("Vis", "visible"), ("Ir", "infrared")):
            folder = out / modality / info["split"]
            folder.mkdir(parents=True, exist_ok=True)
            os.link(args.raw / source / f"{image_id}.png", folder / f"{image_id}.png")
            (folder / f"{image_id}.txt").write_text(label)
    shutil.copy(split_file, out / "split.json")


if __name__ == "__main__":
    main()
