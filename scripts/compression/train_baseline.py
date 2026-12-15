"""
Train baseline pretrained YOLOv8n on NEU-DET.
Hyperparameters aligned with standard YOLOv8/NEU-DET training settings.
"""

import json
from pathlib import Path
import torch
from ultralytics import YOLO

REPO_ROOT = Path(__file__).resolve().parents[2]


def main():
    assert torch.cuda.is_available(), "CUDA not available — check your torch install before training."
    print(f"Training on: {torch.cuda.get_device_name(0)}")

    data_yaml = str(REPO_ROOT / "configs" / "data.yaml")
    model = YOLO("yolov8n.pt")

    model.train(
        data=data_yaml,
        epochs=300,
        imgsz=640,
        batch=16,
        optimizer="SGD",
        lr0=0.01,
        momentum=0.937,
        weight_decay=0.0005,
        cos_lr=True,
        warmup_epochs=3,
        close_mosaic=10,
        patience=50,
        device=0,
        project=str(REPO_ROOT / "runs" / "compression_bench"),
        name="baseline_yolov8n",
        seed=42,
        exist_ok=True,
        pretrained=True,
        verbose=True,
        plots=True,
        workers=4,
    )

    metrics = model.val(
        data=data_yaml,
        split="test",
        imgsz=640,
        device=0,
    )

    weight_path = REPO_ROOT / "runs" / "compression_bench" / "baseline_yolov8n" / "weights" / "best.pt"
    size_mb = weight_path.stat().st_size / (1024 * 1024)

    summary = {
        "config": "baseline_yolov8n",
        "mAP50": float(metrics.box.map50),
        "mAP50_95": float(metrics.box.map),
        "precision": float(metrics.box.mp),
        "recall": float(metrics.box.mr),
        "model_size_MB": round(size_mb, 2),
        "params_M": round(sum(p.numel() for p in model.model.parameters()) / 1e6, 3),
    }

    print("\n=== BASELINE RESULTS ===")
    print(json.dumps(summary, indent=2))

    results_file = REPO_ROOT / "results" / "results_summary.json"
    all_results = []
    if results_file.exists():
        all_results = json.loads(results_file.read_text())
    all_results.append(summary)
    results_file.write_text(json.dumps(all_results, indent=2))
    print(f"\nAppended to {results_file}")


if __name__ == "__main__":
    main()
