import yaml
from pathlib import Path
import json

with open("annotations_0_train.json") as f:
    data = json.load(f)

names = [cat["name"] for cat in data["categories"]]

yaml_data = {
    "path": str(Path("yolo").resolve()),
    "train": "images/train",
    "val": "images/val",
    "test": "images/test",
    "nc": len(names),
    "names": names
}

with open("yolo/data.yaml", "w") as f:
    yaml.dump(yaml_data, f)

print("data.yaml created")