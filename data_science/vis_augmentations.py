# === IR / Low-Light Augmentation Visualizer ===

import random
import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

DATA_ROOT = Path("/content/taco_material_cls/taco_material_cls/train")
N_SAMPLES = 8

# -------------------------
# TUNABLE PARAMETERS
# -------------------------
BRIGHTNESS_SCALE = 0.25     # 0.2–0.6  (darkness level)
CONTRAST_SCALE   = 1.4      # 1.0–2.0
GAUSSIAN_NOISE_STD = 25     # 5–35
GRAIN_STRENGTH     = 0.1   # 0.02–0.15
MOTION_BLUR_KERNEL = 11      # odd number: 3–15
IR_STYLE = True             # convert to grayscale-style IR look
# -------------------------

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
    grain = grain * strength
    out = img.astype(np.float32) + grain
    return np.clip(out, 0, 255).astype(np.uint8)

def simulate_ir(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    ir = cv2.equalizeHist(gray)
    ir = cv2.cvtColor(ir, cv2.COLOR_GRAY2BGR)
    return ir

def low_light_transform(img):
    img = img.astype(np.float32)

    # Brightness reduction
    img = img * BRIGHTNESS_SCALE

    # Contrast scaling
    img = (img - 127) * CONTRAST_SCALE + 127

    img = np.clip(img, 0, 255).astype(np.uint8)

    if IR_STYLE:
        img = simulate_ir(img)

    img = add_gaussian_noise(img, GAUSSIAN_NOISE_STD)
    img = add_grain(img, GRAIN_STRENGTH)
    img = motion_blur(img, MOTION_BLUR_KERNEL)

    return img


# Collect random images
all_images = list(DATA_ROOT.rglob("*.jpg"))
samples = random.sample(all_images, N_SAMPLES)

plt.figure(figsize=(12, 3*N_SAMPLES))

for i, img_path in enumerate(samples):
    img = cv2.imread(str(img_path))
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    aug = low_light_transform(img)
    aug_rgb = cv2.cvtColor(aug, cv2.COLOR_BGR2RGB)

    # Original
    plt.subplot(N_SAMPLES, 2, 2*i+1)
    plt.imshow(img_rgb)
    plt.title("Original")
    plt.axis("off")

    # Augmented
    plt.subplot(N_SAMPLES, 2, 2*i+2)
    plt.imshow(aug_rgb)
    plt.title("Simulated IR / Low Light")
    plt.axis("off")

plt.tight_layout()
plt.show()