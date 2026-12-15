# Ultralytics 8.4.115 Custom Architecture Patch

ES-YOLO adds custom modules (`ECA`, `Channel_Shuffle`, `DMS`, `SPD`, `SPD_Lite`, `ECA_Block`, `Bottleneck_DMS`, `C2f_ESD`, `C2f_DMS_Only`, `C2f_ECA_Only`) into `ultralytics==8.4.115` so custom model YAMLs in `configs/models/` can be parsed and trained directly via `YOLO(...)`.

## Files & Target Paths

Inside your installed `ultralytics` package directory (e.g., `.venv/Lib/site-packages/ultralytics/`):

| File in this folder | Target path in `ultralytics` |
| :--- | :--- |
| `block.py` | `ultralytics/nn/modules/block.py` |
| `modules_init.py` | `ultralytics/nn/modules/__init__.py` |
| `tasks.py` | `ultralytics/nn/tasks.py` |

`es_yolo.patch` is a unified diff generated against clean `ultralytics==8.4.115` containing these exact changes.

## How to Apply (in a fresh environment)

1. Install `ultralytics==8.4.115`:
   ```bash
   pip install ultralytics==8.4.115
   ```
2. Run the patch helper from the repository root:
   ```bash
   python ultralytics_patch/apply_patch.py
   ```
   *(Alternatively, apply `es_yolo.patch` inside `site-packages/` with `git apply` or `patch -p1`.)*
