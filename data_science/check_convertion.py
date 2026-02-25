import json
from pathlib import Path

BASE = Path(".")
YOLO_DIR = BASE / "yolo" / "labels"

SPLITS = ["train", "val", "test"]

def load_coco(split):
    with open(BASE / f"annotations_0_{split}.json") as f:
        return json.load(f)

def build_anns_by_img(coco):
    anns_by_img = {}
    for ann in coco["annotations"]:
        anns_by_img.setdefault(ann["image_id"], []).append(ann)
    return anns_by_img

bad = []  # collect all mismatches

for split in SPLITS:
    coco = load_coco(split)
    anns_by_img = build_anns_by_img(coco)
    images = coco["images"]

    for img in images:
        img_id = img["id"]
        file_name = img["file_name"]
        #stem = Path(file_name).stem
        path_obj = Path(file_name)
        batch = path_obj.parent.name
        stem = path_obj.stem.lower()
        prefixed = f"{batch}_{stem}"
        # COCO bbox count for this image
        coco_n = len(anns_by_img.get(img_id, []))

        # YOLO label path (your conversion uses stem only)
        yolo_path = YOLO_DIR / split / f"{prefixed}.txt"

        if not yolo_path.exists():
            yolo_n = 0
            bad.append((split, file_name, coco_n, yolo_n, "MISSING_YOLO_TXT"))
            continue

        # YOLO line count (ignore empty lines)
        lines = [ln.strip() for ln in yolo_path.read_text().splitlines() if ln.strip()]
        yolo_n = len(lines)

        if coco_n != yolo_n:
            bad.append((split, file_name, coco_n, yolo_n, "COUNT_MISMATCH"))

# Report
if bad:
    print(f"❌ Found {len(bad)} mismatches:")
    for split, fn, coco_n, yolo_n, reason in bad[:200]:  # print first 200
        print(f"[{split}] {fn} | COCO={coco_n} YOLO={yolo_n} | {reason}")
    if len(bad) > 200:
        print(f"... plus {len(bad)-200} more")
else:
    print("✅ All images match: COCO bbox count == YOLO label line count for train/val/test")

# Strong assert (uncomment to hard-fail)
assert not bad, f"Mismatch detected in {len(bad)} images. See printed filenames above."