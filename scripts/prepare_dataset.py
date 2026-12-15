"""
Converts NEU-DET's XML (Pascal VOC) annotations to YOLO .txt format,
and builds a 7:2:1 train/val/test split, stratified by class.
"""

import random
import shutil
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

# ---- CONFIG ----
REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = REPO_ROOT / "data" / "NEU-DET-raw"       # where you extracted the NEU-DET archive
OUT_DIR = REPO_ROOT / "data" / "NEU-DET-yolo"      # script creates this
CLASSES = ["crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches"]
SPLIT_RATIOS = (0.7, 0.2, 0.1)                     # train, val, test
SEED = 42

random.seed(SEED)
CLASS_TO_ID = {c: i for i, c in enumerate(CLASSES)}


def find_pairs(root):
    """Find every XML annotation and its matching image file, anywhere under root."""
    xml_files = list(root.rglob("*.xml"))
    pairs = []
    for xml_path in xml_files:
        stem = xml_path.stem
        img_path = None
        for ext in (".jpg", ".jpeg", ".png", ".bmp"):
            candidate = xml_path.parent.parent / "images" / f"{stem}{ext}"
            if candidate.exists():
                img_path = candidate
                break
            # also check same folder as xml
            candidate2 = xml_path.with_suffix(ext)
            if candidate2.exists():
                img_path = candidate2
                break
        if img_path is None:
            # last resort: search whole tree for a matching filename
            matches = list(root.rglob(f"{stem}.*"))
            matches = [m for m in matches if m.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp")]
            if matches:
                img_path = matches[0]
        if img_path:
            pairs.append((img_path, xml_path))
    return pairs


def convert_annotation(xml_path, img_w, img_h):
    """Parse one Pascal VOC XML file, return list of YOLO-format label lines."""
    tree = ET.parse(xml_path)
    root = tree.getroot()
    lines = []
    for obj in root.findall("object"):
        name = obj.find("name").text.strip().lower().replace(" ", "_")
        if name not in CLASS_TO_ID:
            continue  # skip unknown/garbage labels
        cls_id = CLASS_TO_ID[name]
        bnd = obj.find("bndbox")
        xmin = float(bnd.find("xmin").text)
        ymin = float(bnd.find("ymin").text)
        xmax = float(bnd.find("xmax").text)
        ymax = float(bnd.find("ymax").text)

        cx = ((xmin + xmax) / 2) / img_w
        cy = ((ymin + ymax) / 2) / img_h
        w = (xmax - xmin) / img_w
        h = (ymax - ymin) / img_h
        lines.append(f"{cls_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
    return lines


def get_image_size(xml_path):
    tree = ET.parse(xml_path)
    root = tree.getroot()
    size = root.find("size")
    return int(size.find("width").text), int(size.find("height").text)


def main():
    pairs = find_pairs(RAW_DIR)
    print(f"Found {len(pairs)} image/annotation pairs.")
    if not pairs:
        print("No pairs found — check RAW_DIR path and that the archive was extracted correctly.")
        return

    # group by primary class (for stratified split) — use first object's class in each XML
    by_class = defaultdict(list)
    for img_path, xml_path in pairs:
        tree = ET.parse(xml_path)
        first_obj = tree.getroot().find("object")
        cls_name = first_obj.find("name").text.strip().lower().replace(" ", "_") if first_obj is not None else "unknown"
        by_class[cls_name].append((img_path, xml_path))

    for split in ("train", "val", "test"):
        (OUT_DIR / "images" / split).mkdir(parents=True, exist_ok=True)
        (OUT_DIR / "labels" / split).mkdir(parents=True, exist_ok=True)

    counts = defaultdict(int)
    for cls_name, items in by_class.items():
        random.shuffle(items)
        n = len(items)
        n_train = int(n * SPLIT_RATIOS[0])
        n_val = int(n * SPLIT_RATIOS[1])
        splits = {
            "train": items[:n_train],
            "val": items[n_train:n_train + n_val],
            "test": items[n_train + n_val:],
        }
        for split, split_items in splits.items():
            for img_path, xml_path in split_items:
                img_w, img_h = get_image_size(xml_path)
                lines = convert_annotation(xml_path, img_w, img_h)

                dst_img = OUT_DIR / "images" / split / img_path.name
                dst_lbl = OUT_DIR / "labels" / split / (img_path.stem + ".txt")
                shutil.copy(img_path, dst_img)
                dst_lbl.write_text("\n".join(lines))
                counts[split] += 1

    print("Split complete:", dict(counts))

    yaml_content = f"""path: {OUT_DIR.resolve()}
train: images/train
val: images/val
test: images/test

nc: {len(CLASSES)}
names: {CLASSES}
"""
    (OUT_DIR / "data.yaml").write_text(yaml_content)
    print(f"\ndata.yaml written to {OUT_DIR / 'data.yaml'}")
    print("Dataset ready for training.")


if __name__ == "__main__":
    main()
