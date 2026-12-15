"""
Multi-seed training (from scratch - Ultralytics rebuilds yaml models inside train()).
Usage: python scripts/run_seeds.py <config> <seed>
configs: baseline | es_selective | es_spdlite | es_final
"""
import json
import sys
from pathlib import Path
from ultralytics import YOLO

REPO_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = REPO_ROOT / "configs" / "models"

CONFIGS = {
    "baseline":     "yolov8n.yaml",
    "es_selective": str(MODELS_DIR / "yolov8n_es_selective.yaml"),
    "es_spdlite":   str(MODELS_DIR / "yolov8n_es_spdlite.yaml"),
    "es_final":     str(MODELS_DIR / "yolov8n_es_final.yaml"),
}


def main():
    config, seed = sys.argv[1], int(sys.argv[2])
    assert config in CONFIGS, f"config must be one of {list(CONFIGS)}"
    data_yaml = str(REPO_ROOT / "configs" / "data.yaml")
    model = YOLO(CONFIGS[config])

    model.train(
        data=data_yaml, epochs=300, imgsz=640, batch=16,
        optimizer="SGD", lr0=0.01, momentum=0.937, weight_decay=0.0005,
        cos_lr=True, warmup_epochs=3, close_mosaic=10, patience=50,
        workers=2, device=0,
        project=str(REPO_ROOT / "runs" / "esd_architecture"), name=f"{config}_seed{seed}",
        seed=seed, exist_ok=True, pretrained=False, verbose=True, plots=False,
    )

    metrics = model.val(data=data_yaml, split="test", imgsz=640, device=0)
    ap50 = dict(zip(metrics.box.ap_class_index.tolist(), metrics.box.ap50.tolist()))
    cz = next(i for i, n in metrics.names.items() if n.lower() == "crazing")

    summary = {
        "config": f"{config}_seed{seed}",
        "mAP50": float(metrics.box.map50),
        "mAP50_95": float(metrics.box.map),
        "crazing_mAP50_correct": float(ap50[cz]),   # true per-class mAP@0.5
    }
    print(f"\n=== {config.upper()} SEED {seed} ===")
    print(json.dumps(summary, indent=2))

    rf = REPO_ROOT / "results" / "results_summary.json"
    all_r = json.loads(rf.read_text()) if rf.exists() else []
    all_r.append(summary)
    rf.write_text(json.dumps(all_r, indent=2))


if __name__ == "__main__":
    main()
