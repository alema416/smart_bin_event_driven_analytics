#!/bin/bash
set -e

echo "=== Preparing environment ==="

# TODO: make this generate the env from requirements.txt

#python3 -m venv .venv
#source .venv/bin/activate
#pip install -r requirements.txt || true

source venv/bin/activate

#pip install -r requirements.txt

#echo "=== Unit tests ==="
#pytest tests/unit

echo "=== Hardware tests ==="
pytest tests/hardware.py

#echo "=== Smoke run ==="
#python src/main.py --smoke
