"""
Apply the ES-YOLO custom module modifications to an installed ultralytics==8.4.115 package.

Run this in a fresh virtual environment after `pip install -r requirements.txt`:
    python ultralytics_patch/apply_patch.py
"""

import shutil
import sys
from pathlib import Path

REQUIRED_VERSION = "8.4.115"


def main():
    try:
        import ultralytics
    except ImportError as exc:
        print(f"ERROR: ultralytics is not installed ({exc}). Install requirements first.")
        sys.exit(1)

    installed_version = getattr(ultralytics, "__version__", "unknown")
    if installed_version != REQUIRED_VERSION:
        print(
            f"ERROR: Expected ultralytics=={REQUIRED_VERSION}, found {installed_version}. "
            f"Install the exact version before applying this patch."
        )
        sys.exit(1)

    pkg_dir = Path(ultralytics.__file__).resolve().parent
    patch_dir = Path(__file__).resolve().parent

    targets = [
        (patch_dir / "block.py", pkg_dir / "nn" / "modules" / "block.py"),
        (patch_dir / "modules_init.py", pkg_dir / "nn" / "modules" / "__init__.py"),
        (patch_dir / "tasks.py", pkg_dir / "nn" / "tasks.py"),
    ]

    for src, dst in targets:
        if not src.exists():
            print(f"ERROR: Missing patch source file: {src}")
            sys.exit(1)
        if not dst.exists():
            print(f"ERROR: Target file not found in installed package: {dst}")
            sys.exit(1)

    for src, dst in targets:
        shutil.copy2(src, dst)
        print(f"Patched: {dst}")

    print(f"\nSuccessfully applied ES-YOLO patch to ultralytics {installed_version}.")


if __name__ == "__main__":
    main()
