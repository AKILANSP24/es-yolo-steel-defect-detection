"""
Compression Arm 4 (prep step): Train YOLOv8s as the teacher model for distillation.
Same hyperparameters as the YOLOv8n baseline, for a fair, comparable teacher.
"""

import json
from pathlib import Path
import torch
from ultralytics import YOLO

REPO_ROOT = Path(__file__).resolve().parents[2]


def main():
    assert torch.cuda.is_available(), "CUDA not available"
    print(f"Training on: {torch.cuda.get_device_name(0)}")

    data_yaml = str(REPO_ROOT / "configs" / "data.yaml")
    model = YOLO("yolov8s.pt")  # larger pretrained model

    model.train(
        data=data_yaml,
        epochs=300,
        imgsz=640,
        batch=8,
        nbs=64,
        optimizer="SGD",
        lr0=0.01,
        momentum=0.937,
        weight_decay=0.0005,
        cos_lr=True,
        warmup_epochs=3,
        close_mosaic=10,
        patience=50,
        workers=4,
        device=0,
        project=str(REPO_ROOT / "runs" / "compression_bench"),
        name="teacher_yolov8s",
        seed=42,
        exist_ok=True,
        pretrained=True,
        verbose=True,
        plots=True,
    )

    metrics = model.val(data=data_yaml, split="test", imgsz=640, device=0)

    weight_path = REPO_ROOT / "runs" / "compression_bench" / "teacher_yolov8s" / "weights" / "best.pt"
    size_mb = weight_path.stat().st_size / (1024 * 1024)

    summary = {
        "config": "teacher_yolov8s (not a compression arm - reference only)",
        "mAP50": float(metrics.box.map50),
        "mAP50_95": float(metrics.box.map),
        "precision": float(metrics.box.mp),
        "recall": float(metrics.box.mr),
        "model_size_MB": round(size_mb, 2),
        "params_M": round(sum(p.numel() for p in model.model.parameters()) / 1e6, 3),
    }

    print("\n=== TEACHER (YOLOv8s) RESULTS ===")
    print(json.dumps(summary, indent=2))

    results_file = REPO_ROOT / "results" / "results_summary.json"
    all_results = json.loads(results_file.read_text()) if results_file.exists() else []
    all_results.append(summary)
    results_file.write_text(json.dumps(all_results, indent=2))
    print(f"\nAppended to {results_file}")


if __name__ == "__main__":
    main()
