# ES-YOLO: Lightweight YOLOv8n for Steel Surface Defect Detection on CPU

A final-year mini project studying lightweight architectural modifications (**ES-YOLO**) and model compression techniques on **YOLOv8n** for real-time CPU steel surface defect detection using the **NEU-DET** dataset (6 defect classes: `crazing`, `inclusion`, `patches`, `pitted_surface`, `rolled-in_scale`, `scratches`).

**Author:** Akilan S P, final-year mini project.

---

## Overview

Deploying object detectors on edge CPUs for industrial surface inspection is constrained by compute (GFLOPs) and inference latency rather than accuracy alone. This project evaluates:

1. **Compression benchmark on YOLOv8n**:
   - **PTQ** (Post-Training Quantization, static & dynamic INT8 ONNX)
   - **QAT** (Quantization-Aware Fine-Tuning with EMA weight smoothing and cosine LR)
   - **Structured Pruning** (L2-magnitude local channel pruning from ratios `0.2` to `0.7`, with and without post-pruning ECA)
   - **Knowledge Distillation** (`YOLOv8s` teacher guiding a `YOLOv8n` student)
2. **ES-YOLO architecture** ([`configs/models/yolov8n_es_final.yaml`](configs/models/yolov8n_es_final.yaml)):
   - **ECA in C2f blocks (`C2f_ECA_Only`)**: Adds lightweight 1D-convolution Efficient Channel Attention at the output of C2f blocks with negligible parameter overhead.
   - **SPD-Lite at L5 and L7 (`SPD_Lite`)**: Replaces strided 3×3 convolutions in the deeper backbone stages (layers 5 and 7) with Space-to-Depth (`PixelUnshuffle(2)`) followed by a `1×1` convolution, preserving spatial information in deep downsampling without the parameter growth of full `3×3` SPD. A placement ablation found no benefit from SPD at the early layers, so it is used only at L5 and L7.
   - **P3 detection head removed (P4/P5 only)**: A bounding-box size analysis of all 4,189 annotated defects (`scripts/box_sizes.py`) showed that only 0.1% have a shorter side below 32 px (median 144 px), so the small-object P3 head is almost unused. Removing it cuts the predictions per image from 8,400 to 2,000 and reduces GFLOPs and CPU latency.

---

## Key Results (3 Seeds: 42, 123, 7 — Laptop CPU, 4 Threads)

| Model | Params | GFLOPs | mAP@0.5 (%) | CPU Latency (ms) |
| :--- | :---: | :---: | :---: | :---: |
| **YOLOv8n (baseline)** | 3.01 M | 8.09 | 75.34 ± 1.73 | 36.00 |
| **YOLOv8n Pruned (0.7)** | 1.64 M | 4.79 | 75.76 ± 0.88 | 24.02 |
| **ES-YOLO (final)** | 2.90 M | 5.70 | 74.66 ± 1.95 | 26.03 |

Latency is the median per image on a laptop CPU (4 threads, fused models, one benchmark session).

> **Important note on accuracy:** ES-YOLO's accuracy is the **same as the baseline within seed variation — NOT better**. Its advantage is lower compute (**5.70 vs. 8.09 GFLOPs**) and faster CPU inference (**26.03 ms vs. 36.00 ms** on 4 CPU threads). Structured pruning at ratio `0.7` achieves even lower latency (**24.02 ms**) and 45% fewer parameters (**1.64 M**) while matching baseline accuracy.

---

## Repository Structure

```text
.
├── configs/
│   ├── data.yaml                  # NEU-DET dataset config (relative path placeholder)
│   └── models/                    # ES-YOLO, baseline control, and ablation model YAMLs
├── src/
│   └── eca_modules.py             # ECA_Identity & C2f_ECA_Wrapper for pruned+ECA models
├── ultralytics_patch/
│   ├── apply_patch.py             # Copies modified files into ultralytics==8.4.115
│   ├── es_yolo.patch              # Unified diff against clean ultralytics==8.4.115
│   ├── block.py                   # Custom modules (ECA, SPD_Lite, C2f_ECA_Only, etc.)
│   ├── modules_init.py            # Exported custom modules for ultralytics.nn.modules
│   ├── tasks.py                   # Module registration in parse_model
│   └── README.md                  # Patch details & target paths
├── scripts/
│   ├── prepare_dataset.py         # Converts NEU-DET XMLs to YOLO format (7:2:1 split)
│   ├── box_sizes.py               # Analyzes defect bounding-box pixel scales
│   ├── check_flops.py             # Reports params, GFLOPs, and GMACs for checkpoints
│   ├── train_baseline_scratch.py  # Trains baseline YOLOv8n from scratch (seed 42)
│   ├── run_seeds.py               # Multi-seed training & test evaluation
│   ├── prune_eca_experiment.py    # Structured pruning (with/without ECA) & evaluation
│   ├── bench_final.py             # Interleaved CPU latency benchmark (4 threads)
│   └── compression/               # Compression arms (train_baseline, ptq, qat_v2, teacher, distill)
├── experiments/
│   └── ablation/                  # Architecture & split-point ablation scripts
├── demo/
│   └── es_yolo_live_demo.py       # Local web UI comparing the 3 final models on CPU
├── results/
│   ├── results_summary.json       # Aggregated test metrics across experiments
│   └── prune_eca_results.json     # Pruning + ECA ratio/seed sweep results
├── figures/                       # Summary charts and per-class comparison images
├── requirements.txt
├── LICENSE                        # AGPL-3.0
└── README.md
```

---

## Environment Setup

1. Create and activate a fresh Python virtual environment (Python 3.12 recommended):
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .venv\Scripts\Activate.ps1
   # Linux / macOS:
   source .venv/bin/activate
   ```

2. **Install PyTorch & torchvision first** from the official PyTorch site for your CUDA version (or CPU-only):
   https://pytorch.org/get-started/locally/

3. Install the remaining pinned dependencies:
   ```bash
   pip install -r requirements.txt
   ```

4. **Apply the Ultralytics custom module patch** (required so `YOLO("configs/models/yolov8n_es_final.yaml")` recognizes `C2f_ECA_Only`, `SPD_Lite`, etc.):
   ```bash
   python ultralytics_patch/apply_patch.py
   ```
   *(Make sure `ultralytics==8.4.115` is installed; `apply_patch.py` checks the version before copying.)*

---

## Dataset Setup (NEU-DET)

1. Download the **NEU Surface Defect Database (NEU-DET)** from its official source:
   - Northeastern University faculty page: http://faculty.neu.edu.cn/songkechen/zh_CN/zdylm/263270/list/index.htm
   - Or the Kaggle mirror: https://www.kaggle.com/datasets/kaustubhdikshit/neu-surface-defect-database
2. Extract the archive into `data/NEU-DET-raw/`.
3. Convert Pascal VOC XML annotations to YOLO format and build the stratified 7:2:1 train/val/test split:
   ```bash
   python scripts/prepare_dataset.py
   ```
   This creates `data/NEU-DET-yolo/` matching [`configs/data.yaml`](configs/data.yaml).

---

## Weights (GitHub Releases)

Model `.pt` checkpoints are not committed to Git. Download the three final model weights from **GitHub Releases** and place them in a `weights/` directory at the repository root:

- `weights/baseline_yolov8n.pt` (YOLOv8n trained from scratch, seed 42)
- `weights/pruned_0.7.pt` (Structured pruned YOLOv8n, ratio 0.7, seed 42)
- `weights/es_yolo_final.pt` (ES-YOLO final, seed 42)

---

## Usage

### Train from scratch (multi-seed)
```bash
python scripts/run_seeds.py baseline 42
python scripts/run_seeds.py es_final 42
python scripts/run_seeds.py es_final 123
python scripts/run_seeds.py es_final 7
```

### Structured pruning (with/without ECA)
```bash
python scripts/prune_eca_experiment.py sweep
python scripts/prune_eca_experiment.py run --ratio 0.7 --seed 42 --arm plain
python scripts/prune_eca_experiment.py report
```

### Benchmark CPU latency (4 threads)
Ensure the three weight files are placed in `weights/`, then run:
```bash
python scripts/bench_final.py
```

### Run the live CPU demo
```bash
python demo/es_yolo_live_demo.py
```
This opens a local web interface at `http://127.0.0.1:8000` comparing detection outputs and per-image CPU latency across the three final models.

---

## Acknowledgements & License

- Built on [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) (`ultralytics==8.4.115`), licensed under **AGPL-3.0**. Because this repository includes modified Ultralytics source files in `ultralytics_patch/`, this project is distributed under the **AGPL-3.0** license (see [`LICENSE`](LICENSE)).
- Uses the **NEU-DET** steel surface defect dataset created by Kechen Song and Yunhui Yan (Northeastern University).
