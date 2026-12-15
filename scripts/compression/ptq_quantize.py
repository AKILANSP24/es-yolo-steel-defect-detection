"""
Compression Arm 1: Post-Training Quantization (PTQ) - INT8.
Exports a trained YOLOv8n checkpoint to ONNX with INT8 quantization,
using the NEU-DET training set for calibration, then verifies and evaluates it.
"""

import json
from pathlib import Path
import onnx
from ultralytics import YOLO

REPO_ROOT = Path(__file__).resolve().parents[2]


def main():
    # Use weights/baseline_yolov8n.pt for PTQ, or point to a QAT checkpoint under runs/
    WEIGHT_PATH = REPO_ROOT / "weights" / "baseline_yolov8n.pt"
    assert WEIGHT_PATH.exists(), f"Not found: {WEIGHT_PATH}"

    data_yaml = str(REPO_ROOT / "configs" / "data.yaml")
    model = YOLO(str(WEIGHT_PATH))

    export_path = model.export(
        format="onnx",
        int8=True,
        data=data_yaml,
        imgsz=640,
        dynamic=False,   # static batch = cleanest, most reliable calibration
        batch=1,
    )
    export_path = Path(export_path)
    print(f"\nExported PTQ INT8 model to: {export_path}")

    # --- Self-verification: did quantization actually happen? ---
    onnx_model = onnx.load(str(export_path))
    q_nodes = [n for n in onnx_model.graph.node if n.op_type == "QuantizeLinear"]
    head_q_nodes = [n for n in q_nodes if any(k in n.name.lower() for k in ("dfl", "cv4", "cv5", "proj", "softmax"))]

    size_mb = export_path.stat().st_size / (1024 * 1024)
    print("\n--- Verification ---")
    print(f"File size: {size_mb:.2f} MB (expect ~1.5-2.0 MB; ~6 MB = silent FP32 fallback)")
    print(f"QuantizeLinear nodes found: {len(q_nodes)} (expect dozens; 0 = quantization never ran)")
    print(f"QDQ nodes inside detection head: {len(head_q_nodes)} (expect 0; >0 = head got quantized, will break detections)")

    if len(q_nodes) == 0:
        print("WARNING: No QDQ nodes found — this is likely a silent FP32 fallback, not real INT8.")
    if len(head_q_nodes) > 0:
        print("WARNING: Head-region QDQ nodes detected — detections may collapse to zero.")

    # --- Functional check: does it still detect anything? ---
    test_img_dir = REPO_ROOT / "data" / "NEU-DET-yolo" / "images" / "test"
    test_imgs = list(test_img_dir.glob("*.jpg"))
    if test_imgs:
        ptq_model_check = YOLO(str(export_path))
        pred = ptq_model_check.predict(str(test_imgs[0]), conf=0.25, verbose=False)
        n_dets = len(pred[0].boxes)
        print(f"Test prediction on {test_imgs[0].name}: {n_dets} detection(s) found (0 = likely broken)")

    # --- Full evaluation ---
    ptq_model = YOLO(str(export_path))
    metrics = ptq_model.val(
        data=data_yaml,
        split="test",
        imgsz=640,
    )

    summary = {
        "config": "ptq_int8_yolov8n",
        "mAP50": float(metrics.box.map50),
        "mAP50_95": float(metrics.box.map),
        "precision": float(metrics.box.mp),
        "recall": float(metrics.box.mr),
        "model_size_MB": round(size_mb, 2),
        "qdq_nodes": len(q_nodes),
    }

    print("\n=== PTQ (INT8) RESULTS ===")
    print(json.dumps(summary, indent=2))

    results_file = REPO_ROOT / "results" / "results_summary.json"
    all_results = json.loads(results_file.read_text()) if results_file.exists() else []
    all_results.append(summary)
    results_file.write_text(json.dumps(all_results, indent=2))
    print(f"\nAppended to {results_file}")


if __name__ == "__main__":
    main()
