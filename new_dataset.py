# === Generate Material-Based Classification Dataset (single model: 4 classes incl not_recyclable) ===

import json
import cv2
from pathlib import Path
from tqdm import tqdm
from collections import Counter

# ---------------- CONFIG ----------------
BASE = Path("TACO/data")
OUT_BASE = BASE / "taco_material_cls_clean4nr2"  # <-- changed name
SPLITS = ["train", "val", "test"]

MIN_SHORT_SIDE = 150
MARGIN = 0.35
# ----------------------------------------

debug = Counter()

PLASTIC_SUPERS = {
    "Plastic bag & wrapper", "Other plastic", "Bottle",
    "Bottle cap", "Cup", "Straw", "Styrofoam piece",
    "Lid", "Plastic container", "Plastic utensils",
    "Plastic glooves", "Blister pack", "Squeezable tube"
}

METAL_SUPERS = {"Can", "Pop tab", "Aluminium foil", "Scrap metal"}  # <-- optionally remove Battery from metal
PAPER_SUPERS = {"Carton", "Paper", "Paper bag"}

# Glass is too small in your stats; best to drop it for now.
# GLASS_SUPERS = {"Broken glass", "Glass jar"}

# Curated non-recyclable (VISUALLY COHERENT)
NOT_RECYCLABLE_SUPERS = {
    "Cigarette",
    "Rope & strings",
    "Shoe",
    "Food waste",
    "Battery",
    "Broken glass",
    "Glass jar",
}

# Things you should NEVER train on (label noise)
IGNORE_SUPERS = {"Unlabeled litter"}  # <-- keep only this (drop)

def map_super_to_material(supercat: str):
    if supercat in IGNORE_SUPERS:
        return None
    if supercat in NOT_RECYCLABLE_SUPERS:
        return "not_recyclable"
    if supercat in PLASTIC_SUPERS:
        return "plastic"
    if supercat in METAL_SUPERS:
        return "metal"
    if supercat in PAPER_SUPERS:
        return "paper"
    return None  # drop unknowns

# ---- Create output folders ----
for split in SPLITS:
    for cls in ["plastic", "metal", "paper", "not_recyclable"]:
        (OUT_BASE / split / cls).mkdir(parents=True, exist_ok=True)

# ---- Generation ----
for split in SPLITS:
    print(f"\nProcessing {split}...")

    ann_path = BASE / f"annotations_0_{split}.json"
    coco = json.loads(ann_path.read_text())

    id_to_meta = {c["id"]: (c["name"], c.get("supercategory","")) for c in coco["categories"]}
    images = {im["id"]: im for im in coco["images"]}

    for ann in tqdm(coco["annotations"]):
        x, y, w, h = ann["bbox"]
        if min(w, h) < MIN_SHORT_SIDE:
            continue

        img_meta = images[ann["image_id"]]
        img_path = BASE / img_meta["file_name"]
        img = cv2.imread(str(img_path))
        if img is None:
            continue

        name, supercat = id_to_meta[ann["category_id"]]

        label = map_super_to_material(supercat)
        if label is None:
            continue

        h_img, w_img = img.shape[:2]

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

        debug[(supercat, label)] += 1

        out_dir = OUT_BASE / split / label
        out_name = f"{ann['image_id']}_{ann['id']}.jpg"
        cv2.imwrite(str(out_dir / out_name), crop)

print("\nTop mappings:")
for k, v in debug.most_common(30):
    print(f"{v:6d}  {k}")

print("\nDataset generation complete:", OUT_BASE)
