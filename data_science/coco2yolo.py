import json
import shutil
from pathlib import Path

BASE = Path("../TACO/data/")
OUT = BASE / "yolo"

for split in ["train", "val", "test"]:
    (OUT / "images" / split).mkdir(parents=True, exist_ok=True)
    (OUT / "labels" / split).mkdir(parents=True, exist_ok=True)

def convert_split(split_name):
    ann_file = BASE / f"annotations_0_{split_name}.json"

    with open(ann_file) as f:
        data = json.load(f)

    images = {img["id"]: img for img in data["images"]}
    categories = data["categories"]
    cat_id_map = {cat["id"]: i for i, cat in enumerate(categories)}

    anns_by_img = {}
    for ann in data["annotations"]:
        anns_by_img.setdefault(ann["image_id"], []).append(ann)

    for img_id, img in images.items():
        file_name = img["file_name"]  # e.g. batch_6/000079.JPG
        width = img["width"]
        height = img["height"]

        path_obj = Path(file_name)
        batch = path_obj.parent.name
        stem = path_obj.stem.lower()  # normalize case
        ext = path_obj.suffix.lower()

        new_name = f"{batch}_{stem}{ext}"

        src_img_path = BASE / file_name
        dst_img_path = OUT / "images" / split_name / new_name
        dst_label_path = OUT / "labels" / split_name / f"{batch}_{stem}.txt"

        shutil.copy(src_img_path, dst_img_path)

        with open(dst_label_path, "w") as f:
            for ann in anns_by_img.get(img_id, []):
                x, y, w, h = ann["bbox"]

                x_center = (x + w / 2) / width
                y_center = (y + h / 2) / height
                w /= width
                h /= height

                class_id = cat_id_map[ann["category_id"]]

                f.write(f"{class_id} {x_center} {y_center} {w} {h}\n")

for split in ["train", "val", "test"]:
    convert_split(split)


print("Flattened + prefixed conversion complete.")
