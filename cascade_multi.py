import json
import os
import time
from pathlib import Path

import numpy as np
import requests
from tqdm import tqdm
from ultralytics import YOLO


# ---------------- CONFIG ----------------
SMALL_WEIGHTS = "models/y8n_clean4nr2_224/weights/best.pt"
SERVER_URL = "http://192.168.1.52:8000/infer"

THRESHOLDS = [0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]

IMGSZ_SMALL = 640

DATASET_DIR = Path("TACO/data/taco_material_cls_clean4nr2/test")
# ----------------------------------------

EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def send_to_server(img_path):
    with open(img_path, "rb") as f:
        response = requests.post(
            SERVER_URL,
            files={"file": f},
            timeout=99999,
        )
    response.raise_for_status()
    return response.json()


# Load small model
model_small = YOLO(SMALL_WEIGHTS)

nano_param_count = sum(p.numel() for p in model_small.model.parameters())
nano_size_mb = os.path.getsize(SMALL_WEIGHTS) / (1024**2)

print(f"Nano params: {nano_param_count / 1e6:.2f} M")
print(f"Nano file size: {nano_size_mb:.2f} MB")

# Build ground truth mapping
paths = sorted([p for p in DATASET_DIR.rglob("*") if p.suffix.lower() in EXTS])
class_names = sorted({p.parent.name for p in paths})
ds_name_to_idx = {name: idx for idx, name in enumerate(class_names)}

print("Dataset class_names:", class_names)
print("Model class_names:  ", list(model_small.names.values()))

assert set(model_small.names.values()) == set(class_names), "Class-name mismatch!"

for threshold in THRESHOLDS:
    print(f"\n=== Running threshold {threshold:.2f} ===")

    results = []
    nano_latencies = []
    server_latencies = []

    for p in tqdm(paths):
        true_label = ds_name_to_idx[p.parent.name]

        # -------- SMALL MODEL --------
        t0 = time.time()

        r = model_small.predict(
            source=str(p),
            imgsz=IMGSZ_SMALL,
            device="cpu",
            half=False,
            verbose=False,
        )[0]

        dt_small = time.time() - t0
        nano_latencies.append(dt_small)

        small_class_id = int(r.probs.top1)
        small_conf = float(r.probs.top1conf)
        small_name = model_small.names[small_class_id]

        # -------- CASCADE DECISION --------
        if small_conf >= threshold:
            final_class = small_name
            source = "small"
            server_conf = None
            dt_server = None
        else:
            t_server = time.time()
            server_resp = send_to_server(p)
            dt_server = time.time() - t_server
            server_latencies.append(dt_server)

            final_class = server_resp["class_name"]
            server_conf = server_resp["confidence"]
            source = "server"

        final_idx = ds_name_to_idx[final_class]

        results.append(
            {
                "image": str(p),
                "true": int(true_label),
                "pred": int(final_idx),
                "used_model": source,
                "small_conf": small_conf,
                "server_conf": server_conf,
                "small_latency_s": dt_small,
                "server_latency_s": dt_server,
            }
        )

    # Save log
    log_file = f"cascade_results_{threshold:.2f}.json"

    with open(log_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"\nSaved results to {log_file}")

    print(
        f"Nano mean latency: {np.mean(nano_latencies):.4f}s "
        f"std: {np.std(nano_latencies):.4f}s"
    )

    if len(server_latencies) > 0:
        print(
            f"Server RTT mean: {np.mean(server_latencies):.4f}s "
            f"std: {np.std(server_latencies):.4f}s"
        )
    else:
        print("Server RTT: no server calls for this threshold")
