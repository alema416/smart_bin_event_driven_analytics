# === Visualize 10 random classification crops (robust image loading) ===

import json
import random
import cv2
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt

BASE = Path(".")
SPLIT = "train"
ANN_PATH = BASE / f"annotations_0_{SPLIT}.json"

FIXED_SIZE = 640
MARGIN = 0.30
N_SAMPLES = 10

# --- Load annotations ---
coco = json.loads(ANN_PATH.read_text())
images = {im["id"]: im for im in coco["images"]}
annotations = coco["annotations"]

# --- Try to detect image directory ---
POSSIBLE_DIRS = [
    BASE / "images" / SPLIT,
    BASE / SPLIT / "images",
    BASE / "data" / "images",
    BASE / "data" / SPLIT / "images",
    BASE
]

IMG_DIR = None
for d in POSSIBLE_DIRS:
    if d.exists():
        IMG_DIR = d
        break

assert IMG_DIR is not None, "Could not find image directory"

print(f"Using image directory: {IMG_DIR}")

samples = random.sample(annotations, N_SAMPLES)

def square_pad(img):
    h, w = img.shape[:2]
    size = max(h, w)
    padded = np.zeros((size, size, 3), dtype=img.dtype)
    y_offset = (size - h) // 2
    x_offset = (size - w) // 2
    padded[y_offset:y_offset+h, x_offset:x_offset+w] = img
    return padded

plt.figure(figsize=(15, 12))

for i, ann in enumerate(samples):
    img_meta = images[ann["image_id"]]

    # Try direct filename first
    img_path = IMG_DIR / img_meta["file_name"]

    if not img_path.exists():
        # Try searching recursively
        matches = list(BASE.rglob(img_meta["file_name"]))
        if matches:
            img_path = matches[0]
        else:
            print(f"Skipping missing image: {img_meta['file_name']}")
            continue

    img = cv2.imread(str(img_path))
    if img is None:
        print(f"Failed to load: {img_path}")
        continue

    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    h_img, w_img = img.shape[:2]
    x, y, w, h = ann["bbox"]

    # Expand bbox
    x_c = x + w / 2
    y_c = y + h / 2
    w_exp = w * (1 + MARGIN)
    h_exp = h * (1 + MARGIN)

    x1 = int(max(0, x_c - w_exp / 2))
    y1 = int(max(0, y_c - h_exp / 2))
    x2 = int(min(w_img, x_c + w_exp / 2))
    y2 = int(min(h_img, y_c + h_exp / 2))

    crop = img[y1:y2, x1:x2]

    if crop.size == 0:
        continue

    crop_sq = square_pad(crop)
    crop_resized = cv2.resize(crop_sq, (FIXED_SIZE, FIXED_SIZE))

    plt.subplot(2, 5, i + 1)
    plt.imshow(crop_resized)
    plt.axis("off")

plt.tight_layout()
plt.show()