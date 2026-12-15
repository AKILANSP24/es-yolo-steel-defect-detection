"""
Prune-then-Attend experiment.

L2-magnitude local structured pruning on downsampling convs + C2f outer cv1/cv2,
followed by 80 epochs of fine-tuning (SGD lr 1e-3, 3-epoch warm-up, cosine),
with two arms that start from the SAME pruned checkpoint:
    plain : pruned model fine-tuned as-is                (control)
    eca   : ECA inserted after every C2f, then fine-tuned (proposed)
Only difference between arms = ECA.

STEP 1 - pick a ratio (seconds, no training):
    python scripts/prune_eca_experiment.py sweep
STEP 2 - run both arms at the chosen ratio:
    python scripts/prune_eca_experiment.py run --ratio 0.7 --seed 42
    (one arm only: add --arm plain  or  --arm eca)
Later seeds:
    python scripts/prune_eca_experiment.py run --ratio 0.7 --seed 123
    python scripts/prune_eca_experiment.py run --ratio 0.7 --seed 7
Results table (all runs so far):
    python scripts/prune_eca_experiment.py report
"""
import argparse
import copy
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch_pruning as tp
import yaml
from torch.utils.flop_counter import FlopCounterMode
from ultralytics import YOLO
from ultralytics.data.build import build_dataloader, build_yolo_dataset
from ultralytics.utils import DEFAULT_CFG

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
from eca_modules import insert_eca  # noqa: E402

WEIGHT_PATH = REPO_ROOT / "weights" / "baseline_yolov8n.pt"
DATA = str(REPO_ROOT / "configs" / "data.yaml")
OUT_DIR = REPO_ROOT / "runs" / "compression_bench" / "prune_eca"
RESULTS = REPO_ROOT / "results" / "prune_eca_results.json"

EPOCHS, WARMUP_EPOCHS, BASE_LR, BATCH = 80, 3, 0.001, 16
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ------------------------------------------------------------------ helpers
def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_baseline():
    assert WEIGHT_PATH.exists(), f"Not found: {WEIGHT_PATH}"
    yolo = YOLO(str(WEIGHT_PATH))
    net = yolo.model.float().cpu()
    for p in net.parameters():
        p.requires_grad = True
    return yolo, net.eval()


def n_params(net):
    return sum(p.numel() for p in net.parameters())


def gflops(net):
    m = copy.deepcopy(net).float().cpu().eval()
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        m(torch.zeros(1, 3, 640, 640))
    return fc.get_total_flops() / 1e9


def cpu_latency_ms(net, warmup=50, runs=100):
    torch.set_num_threads(4)
    m = copy.deepcopy(net).float().cpu().eval()
    x = torch.randn(1, 3, 640, 640)
    with torch.no_grad():
        for _ in range(warmup):
            m(x)
        t = []
        for _ in range(runs):
            s = time.perf_counter()
            m(x)
            t.append((time.perf_counter() - s) * 1000)
    return float(np.median(t))


def prune(net, ratio):
    """Allow-list structured pruning with a configurable ratio."""
    prunable = []
    for name, m in net.named_modules():
        if not isinstance(m, nn.Conv2d):
            continue
        is_downsample_stem = name in ("model.0.conv", "model.1.conv", "model.3.conv",
                                      "model.5.conv", "model.7.conv")
        is_c2f_outer = (".cv1.conv" in name or ".cv2.conv" in name) and ".m." not in name
        if is_downsample_stem or is_c2f_outer:
            prunable.append(m)
    ignored = [m for m in net.modules() if isinstance(m, nn.Conv2d) and m not in prunable]
    pruner = tp.pruner.MetaPruner(net, torch.randn(1, 3, 640, 640),
                                  importance=tp.importance.MagnitudeImportance(p=2),
                                  pruning_ratio=ratio, ignored_layers=ignored, global_pruning=False)
    pruner.step()
    with torch.no_grad():
        net(torch.randn(1, 3, 640, 640))  # sanity forward pass
    return net


def save_ckpt(net, path, yolo):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": copy.deepcopy(net).cpu().eval(),
                "train_args": yolo.ckpt.get("train_args", {}) if yolo.ckpt else {},
                "epoch": -1}, path)


def load_ckpt(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)["model"]
    except TypeError:
        return torch.load(path, map_location="cpu")["model"]


def finetune(net, seed):
    """Fine-tuning loop with seeding so both arms see identical data order."""
    seed_all(seed)
    net = net.to(DEVICE).train()
    net.args = copy.copy(DEFAULT_CFG)
    for p in net.parameters():
        p.requires_grad = True

    cfg = copy.copy(DEFAULT_CFG)
    cfg.data, cfg.imgsz, cfg.batch = DATA, 640, BATCH
    data_dict = yaml.safe_load(open(DATA))
    data_root = Path(data_dict["path"])
    if not data_root.is_absolute():
        data_root = REPO_ROOT / data_root
    train_path = str(data_root / data_dict["train"])
    dataset = build_yolo_dataset(cfg, train_path, batch=BATCH, data=data_dict, mode="train")
    loader = build_dataloader(dataset, batch=BATCH, workers=4, shuffle=True)

    opt = torch.optim.SGD(net.parameters(), lr=BASE_LR, momentum=0.937, weight_decay=0.0005)
    steps, warm = EPOCHS * len(loader), WARMUP_EPOCHS * len(loader)

    def lr_lambda(s):
        if s < warm:
            return s / max(1, warm)
        return 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    for epoch in range(EPOCHS):
        net.train()
        tot, nb, t0 = 0.0, 0, time.time()
        for batch in loader:
            batch["img"] = batch["img"].to(DEVICE).float() / 255.0
            for k in ("cls", "bboxes", "batch_idx"):
                batch[k] = batch[k].to(DEVICE)
            opt.zero_grad()
            loss, _ = net.loss(batch)
            loss = loss.sum()
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item()
            nb += 1
        if epoch == 0 or (epoch + 1) % 5 == 0:
            print(f"  epoch {epoch+1}/{EPOCHS}  loss {tot/nb:.4f}  lr {opt.param_groups[0]['lr']:.6f}"
                  f"  ({time.time()-t0:.0f}s/epoch)")
    return net.cpu().eval()


def evaluate(path):
    m = YOLO(str(path)).val(data=DATA, split="test", imgsz=640, batch=16,
                            device=0 if DEVICE == "cuda" else "cpu", plots=False, verbose=False)
    names = m.names
    ap50 = dict(zip(m.box.ap_class_index.tolist(), m.box.ap50.tolist()))  # per-class mAP@0.5
    cz = next((i for i, n in names.items() if n.lower() == "crazing"), None)
    return {"mAP50": round(100 * float(m.box.map50), 2),
            "mAP50_95": round(100 * float(m.box.map), 2),
            "precision": round(100 * float(m.box.mp), 2),
            "recall": round(100 * float(m.box.mr), 2),
            "crazing_mAP50": round(100 * ap50.get(cz, float("nan")), 2)}


def append_result(row):
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    rows = json.loads(RESULTS.read_text()) if RESULTS.exists() else []
    rows.append(row)
    RESULTS.write_text(json.dumps(rows, indent=2))


# ------------------------------------------------------------------ commands
def cmd_sweep(_):
    _, base = load_baseline()
    bp, bf = n_params(base), gflops(base)
    print(f"\nbaseline : params {bp/1e6:.3f}M | GFLOPs {bf:.2f}")
    for r in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7):
        _, net = load_baseline()
        prune(net, r)
        p, f = n_params(net), gflops(net)
        print(f"ratio {r:.1f}: params {p/1e6:.3f}M ({100*(1-p/bp):4.1f}% less) | "
              f"GFLOPs {f:.2f} ({100*(1-f/bf):4.1f}% less)")
    print("\nPick a ratio, then run:  "
          "python scripts/prune_eca_experiment.py run --ratio <r> --seed 42")


def cmd_run(a):
    yolo, base = load_baseline()
    tag = f"r{a.ratio}_s{a.seed}"
    raw_path = OUT_DIR / f"pruned_raw_r{a.ratio}.pt"

    if raw_path.exists():
        pruned = load_ckpt(raw_path)
        print(f"Loaded existing pruned checkpoint: {raw_path}")
    else:
        pruned = prune(base, a.ratio)
        save_ckpt(pruned, raw_path, yolo)
        print(f"Pruned at ratio {a.ratio} and saved: {raw_path}")

    _, fresh = load_baseline()
    bp = n_params(fresh)
    print(f"Pruned params {n_params(pruned)/1e6:.3f}M ({100*(1-n_params(pruned)/bp):.1f}% less) "
          f"| GFLOPs {gflops(pruned):.2f}")

    for arm in (["plain", "eca"] if a.arm == "both" else [a.arm]):
        net = copy.deepcopy(pruned)
        if arm == "eca":
            n = insert_eca(net)
            x = torch.randn(1, 3, 640, 640)
            with torch.no_grad():
                d = (net.eval()(x)[0] - copy.deepcopy(pruned).eval()(x)[0]).abs().max().item()
            print(f"\n[eca] ECA inserted into {n} C2f blocks | identity check max diff = {d:.2e} "
                  f"({'OK' if d < 1e-3 else 'NOT identity - stop and report this'})")
        print(f"\n=== Fine-tuning arm '{arm}' (ratio {a.ratio}, seed {a.seed}) ===")
        net = finetune(net, a.seed)
        path = OUT_DIR / f"{arm}_{tag}.pt"
        save_ckpt(net, path, yolo)
        row = {"arm": arm, "ratio": a.ratio, "seed": a.seed, "checkpoint": str(path),
               "params_M": round(n_params(net) / 1e6, 3),
               "param_reduction_pct": round(100 * (1 - n_params(net) / bp), 1),
               "GFLOPs": round(gflops(net), 2),
               "cpu_latency_ms": round(cpu_latency_ms(net), 2),
               **evaluate(path)}
        append_result(row)
        print(json.dumps(row, indent=2))
    cmd_report(a)


def cmd_report(_):
    if WEIGHT_PATH.exists():
        _, base = load_baseline()
        print("\nbaseline YOLOv8n (for reference): "
              f"GFLOPs {gflops(base):.2f} | CPU median {cpu_latency_ms(base):.2f} ms")
    if not RESULTS.exists():
        return
    rows = json.loads(RESULTS.read_text())
    print(f"\n{'arm':<6}{'ratio':>6}{'seed':>6}{'params':>8}{'GFLOPs':>8}{'CPU ms':>8}"
          f"{'mAP50':>8}{'50-95':>7}{'crazing':>9}")
    for r in rows:
        print(f"{r['arm']:<6}{r['ratio']:>6}{r['seed']:>6}{r['params_M']:>8}{r['GFLOPs']:>8}"
              f"{r['cpu_latency_ms']:>8}{r['mAP50']:>8}{r['mAP50_95']:>7}{r['crazing_mAP50']:>9}")
    for ratio in sorted({r["ratio"] for r in rows}):
        pl = {r["seed"]: r["mAP50"] for r in rows if r["ratio"] == ratio and r["arm"] == "plain"}
        ec = {r["seed"]: r["mAP50"] for r in rows if r["ratio"] == ratio and r["arm"] == "eca"}
        common = sorted(set(pl) & set(ec))
        if common:
            diffs = [ec[s] - pl[s] for s in common]
            print(f"\nratio {ratio}: ECA minus plain mAP@0.5 per seed "
                  + ", ".join(f"s{s}: {d:+.2f}" for s, d in zip(common, diffs))
                  + f"  | mean {np.mean(diffs):+.2f}")
            if len(common) >= 3:
                from scipy.stats import ttest_rel
                print(f"  paired t-test p = {ttest_rel([ec[s] for s in common], [pl[s] for s in common]).pvalue:.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("sweep")
    r = sub.add_parser("run")
    r.add_argument("--ratio", type=float, required=True)
    r.add_argument("--seed", type=int, default=42)
    r.add_argument("--arm", choices=["both", "plain", "eca"], default="both")
    sub.add_parser("report")
    args = ap.parse_args()
    {"sweep": cmd_sweep, "run": cmd_run, "report": cmd_report}[args.cmd](args)
