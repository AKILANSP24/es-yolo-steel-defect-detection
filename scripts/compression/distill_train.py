"""
Compression Arm 4: Knowledge Distillation.
Uses Ultralytics' native distillation support (distill_model=) to train
a YOLOv8n student guided by the trained YOLOv8s teacher.
"""

import json
from pathlib import Path
import torch
from ultralytics import YOLO

REPO_ROOT = Path(__file__).resolve().parents[2]


def main():
    assert torch.cuda.is_available(), "CUDA not available"
    print(f"Training on: {torch.cuda.get_device_name(0)}")

    TEACHER_PATH = REPO_ROOT / "runs" / "compression_bench" / "teacher_yolov8s" / "weights" / "best.pt"
    assert TEACHER_PATH.exists(), f"Teacher not found: {TEACHER_PATH} - run train_teacher.py first"

    data_yaml = str(REPO_ROOT / "configs" / "data.yaml")
    student = YOLO("yolov8n.pt")

    student.train(
        data=data_yaml,
        epochs=300,
        imgsz=640,
        batch=8,             # reduced - teacher + student coexist in VRAM
        nbs=64,
        optimizer="SGD",
        lr0=0.008,           # slightly lower than baseline's 0.01 for distillation stability
        momentum=0.937,
        weight_decay=0.0005,
        cos_lr=True,
        warmup_epochs=3,
        close_mosaic=10,
        patience=50,
        workers=4,
        device=0,
        amp=True,
        distill_model=str(TEACHER_PATH),
        dis=6.0,
        project=str(REPO_ROOT / "runs" / "compression_bench"),
        name="distilled_yolov8n",
        seed=42,
        exist_ok=True,
        pretrained=True,
        verbose=True,
        plots=True,
    )

    metrics = student.val(data=data_yaml, split="test", imgsz=640, device=0)

    weight_path = REPO_ROOT / "runs" / "compression_bench" / "distilled_yolov8n" / "weights" / "best.pt"
    size_mb = weight_path.stat().st_size / (1024 * 1024)

    summary = {
        "config": "distilled_yolov8n (teacher=yolov8s)",
        "mAP50": float(metrics.box.map50),
        "mAP50_95": float(metrics.box.map),
        "precision": float(metrics.box.mp),
        "recall": float(metrics.box.mr),
        "model_size_MB": round(size_mb, 2),
        "params_M": round(sum(p.numel() for p in student.model.parameters()) / 1e6, 3),
    }

    print("\n=== KNOWLEDGE DISTILLATION RESULTS ===")
    print(json.dumps(summary, indent=2))

    results_file = REPO_ROOT / "results" / "results_summary.json"
    all_results = json.loads(results_file.read_text()) if results_file.exists() else []
    all_results.append(summary)
    results_file.write_text(json.dumps(all_results, indent=2))
    print(f"\nAppended to {results_file}")


if __name__ == "__main__":
    main()
