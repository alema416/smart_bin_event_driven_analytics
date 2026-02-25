#!/usr/bin/env bash
set -euo pipefail

REPO_URL="https://github.com/pedropro/TACO.git"
REPO_NAME="TACO"

# =========================
# Clone repository (here)
# =========================
if [ ! -d "$REPO_NAME" ]; then
    git clone "$REPO_URL"
else
    echo "Repository '$REPO_NAME' already exists, skipping clone."
fi

cd "$REPO_NAME"

# =========================
# Install dependencies
# =========================
python3 -m pip install --upgrade pip
pip3 install -r requirements.txt

# =========================
# Download dataset
# =========================
python3 download.py

# =========================
# Split dataset
# =========================
python3 detector/split_dataset.py \
    --dataset_dir data \
    --test_percentage 15 \
    --val_percentage 15 \
    --nr_trials 1

# =========================
# Inspect dataset size
# =========================
cd data
du -a | cut -d/ -f2 | sort | uniq -c | sort -nr
