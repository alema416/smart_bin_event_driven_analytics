# VRAM-safe YOLOv8-CLS cascade inference (single-image predict + hard CUDA cleanup)
import os, gc, time
import numpy as np
import pandas as pd
from pathlib import Path
import torch
from ultralytics import YOLO

os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"

# ---------------------------
# CONFIG (EDIT)
# ---------------------------
DATA_ROOT = Path("/content/taco_material_cls_ir")
SPLIT_DIR = DATA_ROOT / "test"

PROJECT = "runs_yolov8cls"
NANO_WEIGHTS = f"{PROJECT}/y8ncls_ir_img320/weights/best.pt"
XL_WEIGHTS   = f"{PROJECT}/y8xcls_ir_img640/weights/best.pt"

IMG_NANO = 640
IMG_XL   = 640

# ultra-safe settings
DEVICE_PREFERRED = 0    # try GPU first
BATCH = 1               # keep 1
thresholds = [0.55,0.60,0.65,0.70,0.75,0.80,0.85,0.90,0.95,1.00]

# ---------------------------
# DATASET LISTING
# ---------------------------
exts = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
paths = sorted([p for p in SPLIT_DIR.rglob("*") if p.suffix.lower() in exts and p.is_file()])
assert len(paths) > 0, f"No images found under: {SPLIT_DIR}"

class_names = sorted({p.parent.name for p in paths})
ds_name_to_idx = {n:i for i,n in enumerate(class_names)}
y_true = np.array([ds_name_to_idx[p.parent.name] for p in paths], dtype=np.int32)
print(f"Found {len(paths)} images in {len(class_names)} classes: {class_names}")

def accuracy(y_true, y_pred):
    return float((y_true == y_pred).mean())

def hard_clear():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

def free_vram_mb():
    if not torch.cuda.is_available():
        return None
    free, total = torch.cuda.mem_get_info()
    return free / (1024**2)

hard_clear()
print("Free VRAM before loading models (MB):", free_vram_mb())

# If VRAM is basically gone, it will OOM no matter what — try CPU automatically.
USE_DEVICE = DEVICE_PREFERRED
if torch.cuda.is_available():
    if free_vram_mb() is not None and free_vram_mb() < 800:  # < ~0.8GB free = risky for any model
        print("⚠️ Very low free VRAM detected -> switching nano to CPU to avoid OOM.")
        USE_DEVICE = "cpu"
else:
    USE_DEVICE = "cpu"

# ---------------------------
# NANO: SINGLE-IMAGE INFERENCE LOOP (no list-of-paths)
# ---------------------------
nano = YOLO(NANO_WEIGHTS)
nano_idx_to_name = {int(k): v for k, v in nano.names.items()}

nano_pred = np.empty(len(paths), dtype=np.int32)
nano_conf = np.empty(len(paths), dtype=np.float32)

print("\nRunning NANO (single-image loop)... device =", USE_DEVICE)
t0 = time.time()

for i, p in enumerate(paths):
    # IMPORTANT: pass a SINGLE PATH STRING, not a list
    r = nano.predict(
        source=str(p),
        imgsz=IMG_NANO,
        batch=BATCH,
        device=USE_DEVICE,
        half=(USE_DEVICE != "cpu"),  # fp16 only on GPU
        verbose=False
    )[0]
    top1 = int(r.probs.top1)
    conf = float(r.probs.top1conf)
    name = nano_idx_to_name[top1]
    nano_pred[i] = ds_name_to_idx[name]
    nano_conf[i] = conf

    # extra safety: clear cache occasionally on GPU
    if (USE_DEVICE != "cpu") and (i % 25 == 0):
        hard_clear()

nano_dt = time.time() - t0
print(f"nano: {nano_dt:.2f}s, acc={accuracy(y_true, nano_pred):.4f}, mean_conf={float(nano_conf.mean()):.3f}")

# Clean nano off GPU before XL
del nano
hard_clear()
print("Free VRAM after nano (MB):", free_vram_mb())

# ---------------------------
# XL: run only on offloaded subset per threshold (single-image loop)
# ---------------------------
# Decide XL device separately (try GPU if free VRAM is sane)
XL_DEVICE = DEVICE_PREFERRED
if torch.cuda.is_available():
    if free_vram_mb() is not None and free_vram_mb() < 2500:  # XL needs more headroom
        print("⚠️ Low free VRAM -> switching XL to CPU.")
        XL_DEVICE = "cpu"
else:
    XL_DEVICE = "cpu"

xl = YOLO(XL_WEIGHTS)
xl_idx_to_name = {int(k): v for k, v in xl.names.items()}

rows = []
rows.append({"mode":"nano-only","T":np.nan,"offload_rate":0.0,"acc":accuracy(y_true, nano_pred), "est_total_s": nano_dt})

for T in thresholds:
    if T >= 1.0:
        idx_off = np.arange(len(paths))
    else:
        idx_off = np.where(nano_conf < T)[0]

    chosen = nano_pred.copy()
    t1 = time.time()

    for j, idx in enumerate(idx_off):
        p = paths[idx]
        r = xl.predict(
            source=str(p),
            imgsz=IMG_XL,
            batch=1,
            device=XL_DEVICE,
            half=(XL_DEVICE != "cpu"),
            verbose=False
        )[0]
        top1 = int(r.probs.top1)
        name = xl_idx_to_name[top1]
        chosen[idx] = ds_name_to_idx[name]

        if (XL_DEVICE != "cpu") and (j % 10 == 0):
            hard_clear()

    xl_subset_dt = time.time() - t1
    rows.append({
        "mode":"cascade",
        "T": T,
        "offload_rate": float(len(idx_off)/len(paths)),
        "acc": accuracy(y_true, chosen),
        "xl_subset_s": xl_subset_dt,
        "est_total_s": nano_dt + xl_subset_dt
    })

df = pd.DataFrame(rows)
df["est_time_per_img_s"] = df["est_total_s"] / len(paths)
df = df.sort_values(["mode","T"], na_position="first").reset_index(drop=True)

print("\nResults:")
print(df)


import matplotlib.pyplot as plt

# keep only cascade rows
d = df[df["mode"] == "cascade"].copy().sort_values("T")
d["offload_pct"] = d["offload_rate"] * 100.0

# 1) Threshold vs cooperative accuracy
plt.figure()
plt.plot(d["T"].to_numpy(), d["acc"].to_numpy(), marker="o")
plt.xlabel("Confidence threshold T (nano offloads if conf < T)")
plt.ylabel("Cooperative accuracy (top-1)")
plt.title("Cooperative accuracy vs confidence threshold")
plt.grid(True)
plt.show()

# 2) Offloaded % vs cooperative accuracy
plt.figure()
plt.plot(d["offload_pct"].to_numpy(), d["acc"].to_numpy(), marker="o")
plt.xlabel("Offloaded samples (% of dataset)")
plt.ylabel("Cooperative accuracy (top-1)")
plt.title("Cooperative accuracy vs offload rate")
plt.grid(True)
plt.show()