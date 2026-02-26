from fastapi import FastAPI, File, UploadFile
from ultralytics import YOLO
from PIL import Image
import time
import io
import torch

# ---------------- CONFIG ----------------
WEIGHTS = "models/y8l_clean4nr2_640/weights/best.pt"
DEVICE = 0 if torch.cuda.is_available() else "cpu"
IMGSZ = 640

# ----------------------------------------

app = FastAPI()
model = YOLO(WEIGHTS)
import os
import numpy as np
latencies = []
param_count = sum(p.numel() for p in model.model.parameters())
model_size_mb = os.path.getsize(WEIGHTS) / (1024**2)

print(f"Model params: {param_count/1e6:.2f} M")
print(f"Model file size: {model_size_mb:.2f} MB")

@app.post("/infer")
async def infer(file: UploadFile = File(...)):

    contents = await file.read()
    img = Image.open(io.BytesIO(contents)).convert("RGB")
    t0 = time.time()
    r = model.predict(
        source=img,
        imgsz=IMGSZ,
        device=DEVICE,
        half=False,
        verbose=False
    )[0]
    dt = time.time() - t0

    latencies.append(dt)
    #print(f"infer took {dt}s, device={DEVICE}")
    class_id = int(r.probs.top1)
    class_name = model.names[class_id]
    confidence = float(r.probs.top1conf)
    print(
        f"infer took {dt:.3f}s | "
        f"mean={np.mean(latencies):.3f}s "
        f"std={np.std(latencies):.3f}s "
        f"n={len(latencies)}"
    )
    return {
        "class_id": class_id,
        "class_name": class_name,
        "confidence": confidence
    }
