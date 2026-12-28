import argparse
import os
from pathlib import Path

from prepare_m3fd import ROOT, voc_to_yolo


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path, required=True)
    raw = parser.parse_args().raw
    out = ROOT / "datasets/llvip"
    (out / "Annotations").mkdir(parents=True)
    for xml in (raw / "Annotations").glob("*.xml"):
        os.link(xml, out / "Annotations" / xml.name)
    for modality in ("visible", "infrared"):
        for split in ("train", "test"):
            folder = out / modality / split
            folder.mkdir(parents=True)
            for image in (raw / modality / split).glob("*.jpg"):
                os.link(image, folder / image.name)
                label = voc_to_yolo(raw / "Annotations" / f"{image.stem}.xml", ("person",))
                (folder / f"{image.stem}.txt").write_text(label)


if __name__ == "__main__":
    main()
