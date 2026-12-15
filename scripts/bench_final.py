"""Fair CPU latency: all models measured in the same session, interleaved rounds."""

import sys
import time
from pathlib import Path
import numpy as np
import torch
from ultralytics import YOLO

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
import eca_modules  # noqa: F401, E402  (needed so pruned+ECA checkpoints load)

MODELS = {
    "baseline":      REPO_ROOT / "weights" / "baseline_yolov8n.pt",
    "pruned_0.7":    REPO_ROOT / "weights" / "pruned_0.7.pt",
    "es_final":      REPO_ROOT / "weights" / "es_yolo_final.pt",
}
ROUNDS, RUNS, WARMUP = 5, 30, 30


def main():
    torch.set_num_threads(4)
    x = torch.randn(1, 3, 640, 640)
    nets = {}
    for k, p in MODELS.items():
        assert p.exists(), f"Weight not found: {p}. Download weights from GitHub Releases into weights/."
        m = YOLO(str(p)).model.float().cpu().eval()
        m.fuse(verbose=False) if hasattr(m, "fuse") else None
        nets[k] = m
    times = {k: [] for k in nets}
    with torch.no_grad():
        for m in nets.values():
            for _ in range(WARMUP):
                m(x)
        for r in range(ROUNDS):
            for k, m in nets.items():
                for _ in range(RUNS):
                    s = time.perf_counter()
                    m(x)
                    times[k].append((time.perf_counter() - s) * 1000)
            print(f"round {r+1}/{ROUNDS} done")
    base = np.median(times["baseline"])
    print(f"\n{'model':<16}{'median ms':>10}{'p95 ms':>9}{'vs baseline':>13}")
    for k, t in times.items():
        med = np.median(t)
        print(f"{k:<16}{med:>10.2f}{np.percentile(t, 95):>9.2f}{100*(med-base)/base:>+12.1f}%")


if __name__ == "__main__":
    main()
