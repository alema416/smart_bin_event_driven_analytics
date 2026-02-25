import json
import random
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import cv2
import yaml

BASE = Path(".")
YOLO_DIR = BASE / "yolo"

# ---------- CONFIG ----------
SPLIT = "test"  # train / val / test
NUM_IMAGES = 8
# ----------------------------

# Load COCO split
with open(BASE / f"annotations_0_{SPLIT}.json") as f:
    coco_data = json.load(f)

images = coco_data["images"]
annotations = coco_data["annotations"]
categories = coco_data["categories"]

# Map category_id -> 0..N-1 (same logic as conversion script)
cat_id_map = {cat["id"]: i for i, cat in enumerate(categories)}
class_names = [cat["name"] for cat in categories]

# Group annotations by image_id
anns_by_img = {}
for ann in annotations:
    anns_by_img.setdefault(ann["image_id"], []).append(ann)

# Pick random images
selected_images = random.sample(images, NUM_IMAGES)

# Generate consistent colors
np.random.seed(42)
colors = np.random.rand(len(class_names), 3)

fig, axes = plt.subplots(NUM_IMAGES, 2, figsize=(10, 4 * NUM_IMAGES))

for row_idx, img_info in enumerate(selected_images):

    img_path = BASE / img_info["file_name"]
    image = cv2.imread(str(img_path))
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    h, w = image.shape[:2]

    # -------- COCO SIDE --------
    coco_img = image.copy()

    for ann in anns_by_img.get(img_info["id"], []):
        x, y, bw, bh = ann["bbox"]
        x1, y1 = int(x), int(y)
        x2, y2 = int(x + bw), int(y + bh)

        class_id = cat_id_map[ann["category_id"]]
        color = colors[class_id]

        cv2.rectangle(coco_img, (x1, y1), (x2, y2),
                      (color * 255).astype(int).tolist(), max(4, w // 500))

    axes[row_idx, 0].imshow(coco_img)
    axes[row_idx, 0].set_title("COCO")
    axes[row_idx, 0].axis("off")

    # -------- YOLO SIDE --------
    yolo_img = image.copy()

    #label_path = YOLO_DIR / "labels" / SPLIT / (Path(img_info["file_name"]).stem + ".txt")
    path_obj = Path(img_info["file_name"])
    batch = path_obj.parent.name
    stem = path_obj.stem.lower()
    prefixed = f"{batch}_{stem}.txt"

    label_path = YOLO_DIR / "labels" / SPLIT / prefixed

    if label_path.exists():
        with open(label_path) as f:
            lines = f.readlines()

        for line in lines:
            parts = line.strip().split()
            class_id = int(parts[0])
            x_center, y_center, bw, bh = map(float, parts[1:])

            # Convert YOLO -> pixel
            x1 = int((x_center - bw / 2) * w)
            y1 = int((y_center - bh / 2) * h)
            x2 = int((x_center + bw / 2) * w)
            y2 = int((y_center + bh / 2) * h)

            color = colors[class_id]

            cv2.rectangle(yolo_img, (x1, y1), (x2, y2),
                          (color * 255).astype(int).tolist(), max(4, w // 500))

    axes[row_idx, 1].imshow(yolo_img)
    axes[row_idx, 1].set_title("YOLO")
    axes[row_idx, 1].axis("off")

plt.tight_layout()
plt.show()