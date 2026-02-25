# === YOLOv8 CLASSIFICATION: Evaluate nano + xlarge on train/val/test (pretty table) ===
# Expects:
#   runs_yolov8cls/classify/y8ncls_imgXXX/weights/best.pt
#   runs_yolov8cls/classify/y8xcls_imgYYY/weights/best.pt
#
# NOTE: For fair comparison, evaluate BOTH at the SAME imgsz_eval.

from ultralytics import YOLO
from pathlib import Path
import pandas as pd

PROJECT = "runs_yolov8cls"

NANO_WEIGHTS   = f"{PROJECT}/y8ncls_img3204/weights/best.pt"
XLARGE_WEIGHTS = f"{PROJECT}/y8xcls_img6402/weights/best.pt"

DATA = "/content/taco_material_cls/taco_material_cls"
#DATA = "/content/drive/MyDrive/TACO/data/taco_material_cls"  # dataset root folder
SPLITS = ["train", "val", "test"]                            # test optional; if missing, it'll error

imgsz_eval = 640  # <-- set ONE value for both models

def eval_cls(weights_path: str, tag: str, imgsz: int):
    p = Path(weights_path)
    assert p.exists(), f"Missing weights: {p}"

    model = YOLO(str(p))
    rows = []

    for split in SPLITS:
        # Ultralytics classification expects split name + data folder
        r = model.val(data=DATA, split=split, imgsz=imgsz, verbose=False, plots=False)

        # Metrics object varies by version; these are the most stable fields:
        # top1/top5: float
        # speed dict: preprocess/inference/postprocess
        rows.append({
            "model": tag,
            "split": split,
            "top1": float(getattr(r, "top1", float("nan"))),
            "top5": float(getattr(r, "top5", float("nan"))),
            "fitness": float(getattr(r, "fitness", float("nan"))),
            "speed_inf_ms": float(getattr(r, "speed", {}).get("inference", float("nan"))),
        })

    return rows

rows = []
rows += eval_cls(NANO_WEIGHTS,   "yolov8n-cls(best)", imgsz_eval)
rows += eval_cls(XLARGE_WEIGHTS, "yolov8x-cls(best)", imgsz_eval)

df = pd.DataFrame(rows)

def pretty(df, split):
    out = df[df["split"] == split].copy()
    out["top1"] = out["top1"].map(lambda x: f"{x:.4f}")
    out["top5"] = out["top5"].map(lambda x: f"{x:.4f}")
    out["speed_inf_ms"] = out["speed_inf_ms"].map(lambda x: f"{x:.2f} ms")
    return out[["model","split","top1","top5","speed_inf_ms","fitness"]].sort_values("model")

display(pretty(df, "train"))
display(pretty(df, "val"))
display(pretty(df, "test"))

print("\n=== TEST SUMMARY ===")
test = df[df["split"]=="test"].set_index("model")
for m in test.index:
    print(f"{m:16s} top1={test.loc[m,'top1']:.4f}  top5={test.loc[m,'top5']:.4f}  inf={test.loc[m,'speed_inf_ms']:.2f}ms")