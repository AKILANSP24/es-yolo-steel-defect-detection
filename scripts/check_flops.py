"""Report parameter count, GFLOPs, and GMACs for trained checkpoints under runs/ or weights/."""

import sys
from pathlib import Path
import torch
from torch.utils.flop_counter import FlopCounterMode
from ultralytics import YOLO
from ultralytics.utils.torch_utils import get_flops

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
import eca_modules  # noqa: F401, E402  (needed so pruned+ECA checkpoints load)


def main():
    candidates = sorted((REPO_ROOT / "runs").rglob("best.pt")) + sorted((REPO_ROOT / "weights").glob("*.pt"))
    for p in candidates:
        try:
            m = YOLO(str(p)).model.float().eval()
        except Exception as e:
            print(f"SKIP {p} ({type(e).__name__})")
            continue
        params = sum(t.numel() for t in m.parameters())
        with FlopCounterMode(display=False) as fc, torch.no_grad():
            m(torch.zeros(1, 3, 640, 640))
        g_torch = fc.get_total_flops() / 1e9
        g_ultra = get_flops(m, 640)
        label = p.stem if p.parent.name == "weights" and p.name != "best.pt" else p.parent.parent.name
        print(f"{label:40s} params {params:>10,}  "
              f"GFLOPs(ultralytics) {g_ultra:5.2f}  GFLOPs(torch) {g_torch:5.2f}  GMACs {g_ultra/2:5.2f}")


if __name__ == "__main__":
    main()
