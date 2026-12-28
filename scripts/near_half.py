import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml
from torch.nn import functional as F
from ultralytics.utils.metrics import compute_ap

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from daaf.router import GROUPS, PATCH

BAND = 0.05
HEIGHT, WIDTH = 512, 640
TILE = 8 * PATCH
IOUS = np.linspace(0.5, 0.95, 10)


def load_pair(path):
    rgb = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
    ir = cv2.imread(str(path).replace("visible", "infrared"), cv2.IMREAD_GRAYSCALE)
    h, w = rgb.shape[:2]
    ratio = min(HEIGHT / h, WIDTH / w)
    new_h, new_w = round(h * ratio), round(w * ratio)
    top, left = (HEIGHT - new_h) // 2, (WIDTH - new_w) // 2
    canvas = np.full((HEIGHT, WIDTH, 4), 114, np.uint8)
    canvas[top : top + new_h, left : left + new_w] = cv2.resize(np.dstack((rgb, ir)), (new_w, new_h))
    labels = np.loadtxt(path.with_suffix(".txt"), ndmin=2).reshape(-1, 5)
    cls, x, y, bw, bh = labels.T
    boxes = np.stack(((x - bw / 2) * new_w, (y - bh / 2) * new_h, (x + bw / 2) * new_w, (y + bh / 2) * new_h), 1)
    boxes += (left, top, left, top)
    area = np.zeros((HEIGHT, WIDTH), np.float32)
    area[top : top + new_h, left : left + new_w] = 1
    area = area.reshape(HEIGHT // TILE, TILE, WIDTH // TILE, TILE).mean((1, 3))
    return torch.from_numpy(canvas).permute(2, 0, 1), np.column_stack((cls, boxes)), area, (left, top, left + new_w, top + new_h)


def conflict_response(x, weight):
    channels = x.shape[1] // 3
    _, conflict, filtered = x.chunk(3, 1)
    _, conflict_weight, filtered_weight = weight.chunk(3, 1)
    maps = []
    for i in torch.arange(channels, device=x.device).chunk(GROUPS):
        y = F.conv2d(conflict[:, i], conflict_weight[:, i]) + F.conv2d(filtered[:, i], filtered_weight[:, i])
        maps.append(F.avg_pool2d(y.norm(dim=1, keepdim=True), PATCH))
    return torch.cat(maps, 1)


@torch.no_grad()
def predict(weights, paths):
    model = torch.load(weights, map_location="cpu", weights_only=False)["model"].cuda().half().eval()
    records, maps = [], {}
    if hasattr(model.fusion, "router"):
        step = model.fusion.router.local[0].in_channels // 3 // GROUPS
        model.fusion.router.register_forward_hook(
            lambda m, x, alpha: maps.update(alpha=alpha[:, ::step, ::PATCH, ::PATCH].float())
        )
        model.fusion.drb.context.register_forward_pre_hook(
            lambda m, x: maps.update(response=conflict_response(x[0].float(), m[0].weight.float()))
        )
    with ThreadPoolExecutor(4) as pool:
        for start in range(0, len(paths), 8):
            images, labels, areas, frames = zip(*pool.map(load_pair, paths[start : start + 8]))
            output = model(torch.stack(images).cuda().half() / 255)[0].float().cpu().numpy()
            for i, (left, top, right, bottom) in enumerate(frames):
                boxes = output[i][output[i][:, 4] > 0.001]
                boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(left, right)
                boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(top, bottom)
                records.append(
                    {"labels": labels[i], "boxes": boxes, "area": areas[i]}
                    | {name: value[i].cpu().numpy() for name, value in maps.items()}
                )
    return records


def response_statistics(records):
    alpha, response = (np.stack([r[k] for r in records]) for k in ("alpha", "response"))
    area = np.broadcast_to(np.stack([r["area"] for r in records])[:, None], alpha.shape)
    near = np.abs(alpha - 0.5) < BAND
    inside = np.average(response[near], weights=area[near])
    outside = np.average(response[~near], weights=area[~near])
    return {
        "near_percent": 100 * float(area[near].sum() / area.sum()),
        "conflict_response_drop_percent": 100 * float(1 - inside / outside),
    }


def box_share(boxes, share):
    x, y = np.arange(0, WIDTH, TILE), np.arange(0, HEIGHT, TILE)
    x1, y1, x2, y2 = (boxes[:, i, None] for i in range(4))
    across = (np.minimum(x2, x + TILE) - np.maximum(x1, x)).clip(0)
    down = (np.minimum(y2, y + TILE) - np.maximum(y1, y)).clip(0)
    return np.einsum("ni,ij,nj->n", down, share, across) / np.maximum(down.sum(1) * across.sum(1), 1e-9)


def match(labels, boxes):
    found = np.full((len(boxes), len(IOUS)), -1)
    a, b = labels[:, None, 1:], boxes[None, :, :4]
    overlap = (np.minimum(a[..., 2:], b[..., 2:]) - np.maximum(a[..., :2], b[..., :2])).clip(0).prod(-1)
    union = (a[..., 2:] - a[..., :2]).prod(-1) + (b[..., 2:] - b[..., :2]).prod(-1) - overlap
    iou = overlap / (union + 1e-7) * (labels[:, None, 0] == boxes[None, :, 5])
    for t, limit in enumerate(IOUS):
        pairs = np.argwhere(iou >= limit)
        pairs = pairs[iou[tuple(pairs.T)].argsort()[::-1]]
        pairs = pairs[np.unique(pairs[:, 1], return_index=True)[1]]
        pairs = pairs[np.unique(pairs[:, 0], return_index=True)[1]]
        found[pairs[:, 1], t] = pairs[:, 0]
    return found


def top_third_ap(records, shares):
    label_share, label_class, box_shares, scores, classes, found = [], [], [], [], [], []
    offset = 0
    for record, share in zip(records, shares):
        labels, boxes = record["labels"], record["boxes"]
        indices = match(labels, boxes)
        label_share.append(box_share(labels[:, 1:], share))
        label_class.append(labels[:, 0])
        box_shares.append(box_share(boxes[:, :4], share))
        scores.append(boxes[:, 4])
        classes.append(boxes[:, 5])
        found.append(np.where(indices >= 0, indices + offset, -1))
        offset += len(labels)
    label_share, label_class, box_shares, scores, classes, found = map(
        np.concatenate, (label_share, label_class, box_shares, scores, classes, found)
    )
    limit = np.quantile(label_share, 2 / 3)
    selected = label_share >= limit
    correct = (found >= 0) & selected[found]
    counted = np.where(found >= 0, correct, (box_shares >= limit)[:, None])
    values = []
    for c in np.unique(label_class[selected]):
        order = np.flatnonzero(classes == c)
        order = order[np.argsort(-scores[order], kind="stable")]
        total = (selected & (label_class == c)).sum()
        for t in range(len(IOUS)):
            hits = correct[order, t][counted[order, t]]
            tp = hits.cumsum()
            values.append(compute_ap(tp / total, tp / np.arange(1, len(hits) + 1))[0] if len(hits) else 0.0)
    return 100 * float(np.mean(values))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", choices=("m3fd", "m3fd_random", "llvip"), required=True)
    parser.add_argument("--daaf", type=Path, required=True, help="DAAF weights.")
    parser.add_argument("--sa", type=Path, required=True, help="SA weights.")
    args = parser.parse_args()
    daaf_weights, sa_weights = args.daaf.resolve(), args.sa.resolve()
    os.chdir(ROOT)
    data = yaml.safe_load(Path(f"configs/data/{args.data}.yaml").read_text())
    folder = Path(data["path"]) / data["test"]
    paths = sorted(p for p in folder.iterdir() if p.suffix in (".png", ".jpg"))
    daaf, sa = predict(daaf_weights, paths), predict(sa_weights, paths)
    shares = [(np.abs(r["alpha"] - 0.5) < BAND).mean(0) for r in daaf]
    result = response_statistics(daaf)
    result |= {"top_third_AP_daaf": top_third_ap(daaf, shares), "top_third_AP_sa": top_third_ap(sa, shares)}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
