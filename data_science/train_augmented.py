# === YOLOv8-CLS (RAM-safe): nano + xlarge, resumable, IR-trained ===
from ultralytics import YOLO
from pathlib import Path
import os

os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"

DATA = "/content/taco_material_cls_ir_balanced"   # <-- changed only this
PROJECT = "/content/drive/MyDrive/TACO/data/runs_yolov8cls"

IMG_N  = 224
IMG_XL = 640

COMMON = dict(
    data=DATA,
    epochs=120,
    patience=30,
    batch=16,
    workers=2,
    device=0,
    amp=True,
    cache=False,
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
#res_n = train_or_resume("y8ncls_ir_img224", "yolov8n-cls.pt", IMG_N)

# xlarge
res_x = train_or_resume("y8scls_ir_img896_ir_balanced", "yolov8s-cls.pt", IMG_XL)