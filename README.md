# DAAF: Dual-Anchor Adaptive Fusion for RGB-Infrared Object Detection

PyTorch code for DAAF, a mid-level RGB-infrared fusion block for YOLO26.

## Installation

```bash
conda env create -f environment.yml
conda activate daaf
```

Place the pretrained `yolo26n/s/m/l/x.pt` files in `weights/`.

## Data

```bash
python scripts/prepare_m3fd.py --raw /path/M3FD_Detection
python scripts/prepare_m3fd.py --raw /path/M3FD_Detection --split random
python scripts/prepare_llvip.py --raw /path/LLVIP
```

The raw M3FD folder contains `Vis`, `Ir` and `Annotation`. The raw LLVIP folder contains `visible`, `infrared` and `Annotations`.

| Dataset | Train | Val | Test | Split |
|---|---|---|---|---|
| M3FD-gcbSplit | 3360 | 420 | 420 | `configs/m3fd_gcb_split.json`, images of the same scene stay in one subset |
| M3FD-rSplit | 3360 | 420 | 420 | `configs/m3fd_random_split.json`, image-level random split |
| LLVIP | 12025 | – | 3463 | official split |

Images are hard-linked, not copied, so the raw data must be on the same disk.

## Training and testing

```bash
python scripts/train.py --data m3fd --size x --fusion daaf --seed 0
python scripts/test.py --weights runs/m3fd/daaf_x_seed0/weights/best.pt
```

`--data` is `m3fd`, `m3fd_random` or `llvip`. `--size` is `n`, `s`, `m`, `l` or `x`.

| `--fusion` | Model |
|---|---|
| `daaf` | proposed model, fusion at P3 |
| `sa` | static averaging |
| `rgb`, `ir` | single modality |
| `router` | router only, no DRB |
| `fixed_rgb`, `fixed_ir` | no router, fixed RGB or IR anchor |
| `residual`, `context` | one DRB branch only |
| `group1` | one α for all channels |
| `no_pool` | router without 4 × 4 average pooling |
| `local` | router without the global logit and centering |
| `p4`, `p5` | last fusion at P4 or P5, with a separate DAAF block on each earlier skip connection |

The recipes are in `configs/train_*.yaml`. Add `--resume` to the same command to continue an interrupted run.

## Analysis

```bash
python scripts/test.py --weights .../best.pt --light
python scripts/cost.py --size x
python scripts/alpha_stats.py --weights .../best.pt
python scripts/near_half.py --data m3fd --daaf .../best.pt --sa .../best.pt
```

These report AP for the dark, mid and light groups of M3FD-gcbSplit, the parameters, GFLOPs and latency, the distribution of α, and the regions where α is close to 0.5.

## Code

| File | Content |
|---|---|
| `daaf/router.py` | router that predicts α |
| `daaf/drb.py` | DRB that predicts Δ |
| `daaf/fusion.py` | DAAF, ablation variants and static averaging |
| `daaf/model.py` | two-stream YOLO26 |
| `daaf/dataset.py` | paired RGB–IR dataset |
| `daaf/trainer.py` | training and evaluation |
| `daaf/resume.py` | exact resume |

## License

This code is released under the [AGPL-3.0](LICENSE) license, the license of Ultralytics YOLO.
