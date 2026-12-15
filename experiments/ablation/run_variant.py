"""
Runs partial-pretrain transfer + training for an SPD split-point variant.
Usage: python experiments/ablation/run_variant.py es_deep
       python experiments/ablation/run_variant.py es_early
"""

import json
import sys
from pathlib import Path
import torch
from ultralytics import YOLO

REPO_ROOT = Path(__file__).resolve().parents[2]


def main():
    variant = sys.argv[1] if len(sys.argv) > 1 else None
    assert variant in ("es_deep", "es_early", "spd_deep_noeca", "eca_only_arch"), "Unknown variant"
    yaml_path = REPO_ROOT / "configs" / "models" / f"yolov8n_{variant}.yaml"
    assert yaml_path.exists(), f"Not found: {yaml_path}"

    # --- partial pretrain transfer ---
    model = YOLO(str(yaml_path))
    state = model.model.state_dict()
    pretrained = YOLO("yolov8n.pt").model.state_dict()

    matched = {n: pretrained[n].clone() for n, p in state.items()
               if n in pretrained and pretrained[n].shape == p.shape}
    print(f"Transferred {len(matched)} / {len(state)} layers.")
    state.update(matched)
    model.model.load_state_dict(state)

    # --- train ---
    assert torch.cuda.is_available()
    data_yaml = str(REPO_ROOT / "configs" / "data.yaml")
    run_project = str(REPO_ROOT / "runs" / "esd_architecture")
    model.train(
        data=data_yaml, epochs=300, imgsz=640, batch=16,
        optimizer="SGD", lr0=0.01, momentum=0.937, weight_decay=0.0005,
        cos_lr=True, warmup_epochs=3, close_mosaic=10, patience=50,
        workers=2, device=0,
        project=run_project, name=variant,
        seed=42, exist_ok=True, pretrained=False, verbose=True, plots=True,
    )

    metrics = model.val(data=data_yaml, split="test", imgsz=640, device=0)

    weight_path = REPO_ROOT / "runs" / "esd_architecture" / variant / "weights" / "best.pt"
    size_mb = weight_path.stat().st_size / (1024 * 1024)

    summary = {
        "config": f"{variant} (SPD split-point variant)",
        "mAP50": float(metrics.box.map50),
        "mAP50_95": float(metrics.box.map),
        "precision": float(metrics.box.mp),
        "recall": float(metrics.box.mr),
        "model_size_MB": round(size_mb, 2),
        "params_M": round(sum(p.numel() for p in model.model.parameters()) / 1e6, 3),
    }
    print(f"\n=== {variant.upper()} RESULTS ===")
    print(json.dumps(summary, indent=2))

    rf = REPO_ROOT / "results" / "results_summary.json"
    all_r = json.loads(rf.read_text()) if rf.exists() else []
    all_r.append(summary)
    rf.write_text(json.dumps(all_r, indent=2))


if __name__ == "__main__":
    main()
