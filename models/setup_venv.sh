#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────
#  setup_venv.sh — create & activate the benchmark venv
#
#  Usage:
#    bash setup_venv.sh           # auto-detects CUDA / CPU
#    bash setup_venv.sh --cpu     # force CPU-only torch
#    bash setup_venv.sh --cuda 121  # CUDA 12.1
#    bash setup_venv.sh --cuda 118  # CUDA 11.8
# ─────────────────────────────────────────────────────────────

set -euo pipefail

VENV_DIR="venv_yolo_bench"
TORCH_INDEX=""
FORCE_CPU=false

# ── Parse args ───────────────────────────────────────────────
while [[ $# -gt 0 ]]; do
  case $1 in
    --cpu)   FORCE_CPU=true ;;
    --cuda)  TORCH_INDEX="https://download.pytorch.org/whl/cu${2}"; shift ;;
    *) echo "Unknown arg: $1"; exit 1 ;;
  esac
  shift
done

# ── Auto-detect CUDA if not forced ───────────────────────────
if [[ "$FORCE_CPU" == false && -z "$TORCH_INDEX" ]]; then
  if command -v nvcc &>/dev/null; then
    CUDA_VER=$(nvcc --version | grep -oP 'release \K[\d.]+' | tr -d '.')
    # Map e.g. 12.1 → cu121, 11.8 → cu118
    TORCH_INDEX="https://download.pytorch.org/whl/cu${CUDA_VER:0:3}"
    echo "✔ Detected CUDA ${CUDA_VER:0:4} → using ${TORCH_INDEX}"
  elif [[ "$(uname -m)" == "arm64" || "$(uname -m)" == "aarch64" ]]; then
    echo "✔ ARM detected (Apple MPS / Jetson) — using default PyPI torch"
  else
    echo "✔ No CUDA found — installing CPU-only torch"
    TORCH_INDEX="https://download.pytorch.org/whl/cpu"
  fi
fi

# ── Create venv ───────────────────────────────────────────────
echo ""
echo "Creating virtual environment: ${VENV_DIR}/"
python3 -m venv "${VENV_DIR}"
source "${VENV_DIR}/bin/activate"
pip install --quiet --upgrade pip wheel

# ── Install deps ──────────────────────────────────────────────
echo "Installing dependencies …"
if [[ -n "$TORCH_INDEX" ]]; then
  pip install -r requirements.txt --extra-index-url "${TORCH_INDEX}"
else
  pip install -r requirements.txt
fi

# ── Done ──────────────────────────────────────────────────────
echo ""
echo "─────────────────────────────────────────────"
echo "  ✓  venv ready: ${VENV_DIR}/"
echo ""
echo "  Activate:  source ${VENV_DIR}/bin/activate"
echo "  Run bench: python benchmark_yolo.py"
echo "─────────────────────────────────────────────"
