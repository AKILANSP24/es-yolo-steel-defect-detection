"""Train the two SPD variants (seed 42) with the same settings as the baseline/ES-YOLO,
then evaluate each on the TEST split."""

from pathlib import Path
from ultralytics import YOLO

REPO_ROOT = Path(__file__).resolve().parents[2]
LOAD_PRETRAINED = False   # set True if loading COCO backbone weights
DATA = str(REPO_ROOT / "configs" / "data.yaml")
VARIANTS = {
    "es_spdlite_s42":  str(REPO_ROOT / "configs" / "models" / "yolov8n_es_spdlite.yaml"),
    "wang_recipe_s42": str(REPO_ROOT / "configs" / "models" / "yolov8n_wang_recipe.yaml"),
}


def main():
    results = {}
    project_dir = str(REPO_ROOT / "runs" / "spd_variants")
    for name, cfg in VARIANTS.items():
        model = YOLO(cfg)
        if LOAD_PRETRAINED:
            model.load("yolov8n.pt")
        model.train(data=DATA, epochs=300, patience=50, batch=16, imgsz=640,
                    optimizer="SGD", lr0=0.01, seed=42, deterministic=True,
                    project=project_dir, name=name, exist_ok=True, workers=4)

        best = str(REPO_ROOT / "runs" / "spd_variants" / name / "weights" / "best.pt")
        m = YOLO(best).val(data=DATA, split="test", imgsz=640, batch=16, plots=False)
        ap50 = dict(zip(m.box.ap_class_index.tolist(), m.box.ap50.tolist()))
        cz = next(i for i, n in m.names.items() if n.lower() == "crazing")
        results[name] = (100 * m.box.map50, 100 * m.box.map, 100 * ap50[cz], best)

    print("\n=== TEST SET RESULTS ===")
    print(f"{'model':<18}{'mAP50':>8}{'mAP50-95':>10}{'crazing':>9}")
    for n, (a, b, c, p) in results.items():
        print(f"{n:<18}{a:>8.2f}{b:>10.2f}{c:>9.2f}   {p}")


if __name__ == "__main__":
    main()
