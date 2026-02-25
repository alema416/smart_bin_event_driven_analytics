# === YOLOv8-CLS (RAM-safe): nano + xlarge, resumable ===
from ultralytics import YOLO
from pathlib import Path
import os

# (optional) reduce fragmentation + dataloader memory spikes
os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"

DATA = "/content/taco_material_cls/taco_material_cls"
#DATA = "/content/drive/MyDrive/TACO/data/taco_material_cls"
PROJECT = "/content/drive/MyDrive/TACO/data/runs_yolov8cls"

IMG_N  = 320   # you're fine to use 640 here
IMG_XL = 640   # keep same first; only bump later if you really need

COMMON = dict(
    data=DATA,
    epochs=120,
    patience=30,
    batch=16,          #32 for nano,
    workers=2,         #2 for nano,
    device=0,
    amp=True,
    cache=False,       # <-- critical (no RAM caching)
    optimizer="auto",
    seed=0,
    deterministic=False,
    save=True,
    plots=False,
    save_period=-1,
    project=PROJECT,
)

def train_or_resume(run_name: str, model_init: str, imgsz: int):
    run_dir = Path(PROJECT) / run_name
    last_ckpt = run_dir / "weights" / "last.pt"
    if last_ckpt.exists():
        print(f"🔁 Resuming: {last_ckpt}")
        return YOLO(str(last_ckpt)).train(resume=True)
    else:
        print(f"🆕 Fresh run: {run_name}")
        return YOLO(model_init).train(name=run_name, imgsz=imgsz, **COMMON)

# nano
# res_n = train_or_resume("y8ncls_img320", "yolov8n-cls.pt", IMG_N)

# xlarge
res_x = train_or_resume("y8xcls_img640", "yolov8x-cls.pt", IMG_XL)