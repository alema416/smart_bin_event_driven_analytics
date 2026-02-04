#!/bin/bash
set -e

echo "=== Preparing environment ==="

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt || true

#echo "=== Unit tests ==="
#pytest tests/unit

echo "=== Hardware tests ==="
pytest tests/hardware.py

#echo "=== Smoke run ==="
#python src/main.py --smoke
