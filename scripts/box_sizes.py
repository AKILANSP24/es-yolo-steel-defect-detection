"""Analyze ground-truth defect bounding-box sizes across the NEU-DET YOLO labels."""

from pathlib import Path
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
LABELS_DIR = REPO_ROOT / "data" / "NEU-DET-yolo" / "labels"
NAMES = ["crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches"]


def main():
    assert LABELS_DIR.exists(), f"Not found: {LABELS_DIR} — run scripts/prepare_dataset.py first."
    sizes = {n: [] for n in NAMES}
    for f in LABELS_DIR.rglob("*.txt"):
        for line in f.read_text().split("\n"):
            if line.strip():
                c, x, y, w, h = map(float, line.split())
                sizes[NAMES[int(c)]].append(min(w, h) * 640)   # shorter side, in px at 640 input
    allv = np.concatenate([np.array(v) for v in sizes.values()])
    print(f"{'class':<16}{'boxes':>6}{'median px':>10}{'<16px %':>9}{'<32px %':>9}")
    for n, v in sizes.items():
        v = np.array(v)
        print(f"{n:<16}{len(v):>6}{np.median(v):>10.0f}{100*(v<16).mean():>8.1f}%{100*(v<32).mean():>8.1f}%")
    print(f"{'ALL':<16}{len(allv):>6}{np.median(allv):>10.0f}{100*(allv<16).mean():>8.1f}%{100*(allv<32).mean():>8.1f}%")


if __name__ == "__main__":
    main()
