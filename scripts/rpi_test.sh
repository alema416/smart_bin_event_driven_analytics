#!/bin/bash
set -e

echo "=== Preparing environment ==="

# FIX !
#python3 -m venv .venv
#source .venv/bin/activate
#pip install -r requirements.txt || true
#python3 -m venv .venv
source home/amax/smart/smart_bin_event_driven_analytics/venv/bin/activate

#pip install -r requirements.txt

#echo "=== Unit tests ==="
#pytest tests/unit

echo "=== Hardware tests ==="
pytest tests/hardware.py

#echo "=== Smoke run ==="
#python src/main.py --smoke
