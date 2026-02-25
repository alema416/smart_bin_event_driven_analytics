# === Generate IR-augmented classification dataset ===

import cv2
import numpy as np
from pathlib import Path
import shutil

SRC_ROOT = Path("/content/taco_material_cls/taco_material_cls")
DST_ROOT = Path("/content/taco_material_cls_ir")

# ---- IR PARAMETERS ----
BRIGHTNESS_SCALE = 0.25
CONTRAST_SCALE = 1.4
GAUSSIAN_NOISE_STD = 25
GRAIN_STRENGTH = 0.1
MOTION_BLUR_KERNEL = 11
IR_STYLE = True
# -----------------------

def motion_blur(img, k):
    kernel = np.zeros((k, k))
    kernel[int((k-1)/2), :] = np.ones(k)
    kernel = kernel / k
    return cv2.filter2D(img, -1, kernel)

def add_gaussian_noise(img, std):
    noise = np.random.normal(0, std, img.shape).astype(np.float32)
    noisy = img.astype(np.float32) + noise
    return np.clip(noisy, 0, 255).astype(np.uint8)

def add_grain(img, strength):
    grain = np.random.uniform(-255, 255, img.shape).astype(np.float32)
    grain *= strength
    out = img.astype(np.float32) + grain
    return np.clip(out, 0, 255).astype(np.uint8)

def simulate_ir(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    ir = cv2.equalizeHist(gray)
    return cv2.cvtColor(ir, cv2.COLOR_GRAY2BGR)

def low_light_transform(img):
    img = img.astype(np.float32)
    img *= BRIGHTNESS_SCALE
    img = (img - 127) * CONTRAST_SCALE + 127
    img = np.clip(img, 0, 255).astype(np.uint8)

    if IR_STYLE:
        img = simulate_ir(img)

    img = add_gaussian_noise(img, GAUSSIAN_NOISE_STD)
    img = add_grain(img, GRAIN_STRENGTH)
    img = motion_blur(img, MOTION_BLUR_KERNEL)

    return img

if DST_ROOT.exists():
    shutil.rmtree(DST_ROOT)

for split in ["train", "val", "test"]:
    for class_dir in (SRC_ROOT / split).iterdir():
        if not class_dir.is_dir():
            continue

        dst_class_dir = DST_ROOT / split / class_dir.name
        dst_class_dir.mkdir(parents=True, exist_ok=True)

        for img_path in class_dir.glob("*.jpg"):
            img = cv2.imread(str(img_path))
            aug = low_light_transform(img)
            cv2.imwrite(str(dst_class_dir / img_path.name), aug)

print("✅ IR dataset generated at:", DST_ROOT)