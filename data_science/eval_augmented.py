# === YOLOv8-CLS baseline via PREDICT() (inference pipeline) on train/val/test ===
from ultralytics import YOLO
from pathlib import Path
import numpy as np
import pandas as pd
import time

PROJECT = "runs_yolov8cls"
NANO_WEIGHTS   = f"{PROJECT}/y8ncls_ir_img320/weights/best.pt"
XLARGE_WEIGHTS = f"{PROJECT}/y8xcls_ir_img640/weights/best.pt"

DATA = Path("/content/taco_material_cls_ir")
SPLITS = ["train", "val", "test"]

imgsz_eval = 640
DEVICE = 0
BATCH = 1  # keep 1 if you want to mirror your cascade exactly

exts = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

def accuracy(y_true, y_pred):
    return float((y_true == y_pred).mean())

def eval_predict(weights_path: str, tag: str, split: str, imgsz: int):
    split_dir = DATA / split
    paths = sorted([p for p in split_dir.rglob("*") if p.suffix.lower() in exts and p.is_file()])
    assert len(paths) > 0, f"No images under {split_dir}"

    # dataset label mapping from folders
    class_names = sorted({p.parent.name for p in paths})
    ds_name_to_idx = {n:i for i,n in enumerate(class_names)}
    y_true = np.array([ds_name_to_idx[p.parent.name] for p in paths], dtype=np.int32)

    model = YOLO(weights_path)
    idx_to_name = {int(k): v for k, v in model.names.items()}

    y_pred = np.empty(len(paths), dtype=np.int32)

    t0 = time.time()
    for i, p in enumerate(paths):
        r = model.predict(
            source=str(p),
            imgsz=imgsz,
            batch=1,
            device=DEVICE,
            half=True,
            verbose=False
        )[0]
        name = idx_to_name[int(r.probs.top1)]
        y_pred[i] = ds_name_to_idx[name]
    dt = time.time() - t0

    return {
        "model": tag,
        "split": split,
        "top1": accuracy(y_true, y_pred),
        "n": len(paths),
        "time_s": dt,
        "speed_inf_ms": (dt / len(paths)) * 1000.0,
    }

rows = []
for split in SPLITS:
    rows.append(eval_predict(NANO_WEIGHTS, "yolov8n-cls(best)", split, imgsz_eval))
    rows.append(eval_predict(XLARGE_WEIGHTS, "yolov8x-cls(best)", split, imgsz_eval))

df = pd.DataFrame(rows)

def pretty(df, split):
    out = df[df["split"] == split].copy()
    out["top1"] = out["top1"].map(lambda x: f"{x:.4f}")
    out["speed_inf_ms"] = out["speed_inf_ms"].map(lambda x: f"{x:.2f} ms")
    return out[["model","split","top1","speed_inf_ms","n"]].sort_values("model")

display(pretty(df, "train"))
display(pretty(df, "val"))
display(pretty(df, "test"))

print("\n=== TEST SUMMARY (predict-based) ===")
test = df[df["split"]=="test"].set_index("model")
for m in test.index:
    print(f"{m:16s} top1={float(test.loc[m,'top1']):.4f}  inf={float(test.loc[m,'speed_inf_ms']):.2f}ms")