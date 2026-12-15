"""Ablation training script: SPD-Conv isolated (standard C2f)."""

import json
from pathlib import Path
import torch
from ultralytics import YOLO

REPO_ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT = REPO_ROOT / "runs" / "esd_architecture" / "spd_only_partial_pretrained" / "spd_only_partial_pretrained.pt"


def main():
    assert torch.cuda.is_available()
    assert CHECKPOINT.exists(), f"Not found: {CHECKPOINT}"
    print(f"Training on: {torch.cuda.get_device_name(0)}")

    data_yaml = str(REPO_ROOT / "configs" / "data.yaml")
    model = YOLO(str(CHECKPOINT))

    model.train(
        data=data_yaml,
        epochs=300, imgsz=640, batch=16,
        optimizer="SGD", lr0=0.01, momentum=0.937, weight_decay=0.0005,
        cos_lr=True, warmup_epochs=3, close_mosaic=10, patience=50,
        workers=2, device=0,
        project=str(REPO_ROOT / "runs" / "esd_architecture"), name="spd_only_ablation",
        seed=42, exist_ok=True, pretrained=False, verbose=True, plots=True,
    )

    metrics = model.val(data=data_yaml, split="test", imgsz=640, device=0)

    weight_path = REPO_ROOT / "runs" / "esd_architecture" / "spd_only_ablation" / "weights" / "best.pt"
    size_mb = weight_path.stat().st_size / (1024 * 1024)

    summary = {
        "config": "spd_only_ablation (SPD-Conv isolated, standard C2f)",
        "mAP50": float(metrics.box.map50),
        "mAP50_95": float(metrics.box.map),
        "precision": float(metrics.box.mp),
        "recall": float(metrics.box.mr),
        "model_size_MB": round(size_mb, 2),
        "params_M": round(sum(p.numel() for p in model.model.parameters()) / 1e6, 3),
    }
    print("\n=== SPD-ONLY ABLATION RESULTS ===")
    print(json.dumps(summary, indent=2))

    results_file = REPO_ROOT / "results" / "results_summary.json"
    all_results = json.loads(results_file.read_text()) if results_file.exists() else []
    all_results.append(summary)
    results_file.write_text(json.dumps(all_results, indent=2))
    print(f"\nAppended to {results_file}")


if __name__ == "__main__":
    main()
