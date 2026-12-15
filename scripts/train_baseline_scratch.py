"""Control experiment: plain YOLOv8n trained from scratch (no pretrained weights),
for a fair apples-to-apples comparison against ES-YOLO."""

from pathlib import Path
import json
import torch
from ultralytics import YOLO

REPO_ROOT = Path(__file__).resolve().parents[1]


def main():
    assert torch.cuda.is_available()
    data_yaml = str(REPO_ROOT / "configs" / "data.yaml")
    model = YOLO("yolov8n.yaml")  # architecture only, no weights loaded

    model.train(
        data=data_yaml, epochs=300, imgsz=640, batch=16,
        optimizer="SGD", lr0=0.01, momentum=0.937, weight_decay=0.0005,
        cos_lr=True, warmup_epochs=3, close_mosaic=10, patience=50,
        workers=4, device=0, pretrained=False,
        project=str(REPO_ROOT / "runs" / "esd_architecture"), name="baseline_scratch",
        seed=42, exist_ok=True, verbose=True, plots=True,
    )

    metrics = model.val(data=data_yaml, split="test", imgsz=640, device=0)
    summary = {
        "config": "baseline_yolov8n_from_scratch (control, no pretraining)",
        "mAP50": float(metrics.box.map50), "mAP50_95": float(metrics.box.map),
        "precision": float(metrics.box.mp), "recall": float(metrics.box.mr),
    }
    print(json.dumps(summary, indent=2))
    rf = REPO_ROOT / "results" / "results_summary.json"
    all_r = json.loads(rf.read_text()) if rf.exists() else []
    all_r.append(summary)
    rf.write_text(json.dumps(all_r, indent=2))


if __name__ == "__main__":
    main()
