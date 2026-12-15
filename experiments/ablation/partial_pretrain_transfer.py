"""
Partial pretraining transfer for ESD-YOLO.
Loads COCO-pretrained YOLOv8n weights into every layer that is structurally
unchanged, leaving only the new SPD/DMS/ECA layers randomly initialized.
"""

from pathlib import Path
import torch
from ultralytics import YOLO

REPO_ROOT = Path(__file__).resolve().parents[2]
ESD_YAML = REPO_ROOT / "configs" / "models" / "yolov8n_esd.yaml"


def main():
    # Fresh ESD-YOLO with random weights
    esd_model = YOLO(str(ESD_YAML))
    esd_state = esd_model.model.state_dict()

    # Standard pretrained YOLOv8n
    pretrained_model = YOLO("yolov8n.pt")
    pretrained_state = pretrained_model.model.state_dict()

    matched = {}
    skipped = []

    for name, param in esd_state.items():
        if name in pretrained_state and pretrained_state[name].shape == param.shape:
            matched[name] = pretrained_state[name].clone()
        else:
            skipped.append(name)

    print(f"Transferred {len(matched)} / {len(esd_state)} layers from COCO-pretrained weights.")
    print(f"Remaining {len(skipped)} layers stay randomly initialized (new SPD/DMS/ECA components).")
    print("\nSample of skipped (new) layers:")
    for name in skipped[:10]:
        print(f"  {name}")

    esd_state.update(matched)
    esd_model.model.load_state_dict(esd_state)

    save_dir = REPO_ROOT / "runs" / "esd_architecture" / "esd_partial_pretrained"
    save_dir.mkdir(parents=True, exist_ok=True)
    save_path = save_dir / "esd_yolo_partial_pretrained.pt"

    ckpt = {"model": esd_model.model, "epoch": -1}
    torch.save(ckpt, save_path)

    if save_path.exists():
        print(f"\nVERIFIED: saved to {save_path} ({save_path.stat().st_size/1024:.1f} KB)")
    else:
        print("FAILED: file not found after save.")


if __name__ == "__main__":
    main()
