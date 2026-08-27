#!/usr/bin/env bash
# Sets up this repo for serving on a Linux box with an NVIDIA GPU.
# Installs and verifies each dependency one at a time (not one bulk
# `pip install -r requirements.txt`) so a failure points at exactly one
# cause. Safe to re-run - each step skips work that's already done.
set -e

cd "$(dirname "$0")"

echo "=== Step 0: confirm the GPU is visible ==="
if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "nvidia-smi not found. This script targets a Linux box with an NVIDIA"
  echo "driver already installed - install/confirm the driver first."
  exit 1
fi
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
echo

echo "=== Step 1: Python virtualenv ==="
if [ ! -d .venv ]; then
  python3 -m venv .venv
  echo "created .venv"
else
  echo ".venv already exists, reusing it"
fi
PY=.venv/bin/python
PIP=.venv/bin/pip
"$PY" --version
echo

echo "=== Step 2: PyTorch (GPU build) ==="
"$PIP" install --upgrade pip -q
"$PIP" install torch -q
if ! "$PY" -c "import torch; assert torch.cuda.is_available()" 2>/dev/null; then
  echo "torch installed but torch.cuda.is_available() is False."
  echo "The default 'pip install torch' didn't give a CUDA build that this"
  echo "driver accepts. Check https://pytorch.org/get-started/locally/ for"
  echo "the install command matching this machine's driver/CUDA version"
  echo "(shown above in Step 0), run it manually inside .venv, then re-run"
  echo "this script - it will skip back to Step 3 once this check passes."
  exit 1
fi
"$PY" -c "import torch; print('torch', torch.__version__, '- CUDA OK:', torch.cuda.get_device_name(0))"
echo

echo "=== Step 3: image/geometry libraries (one at a time) ==="
for pkg in opencv-python-headless numpy shapely scikit-image scipy matplotlib; do
  echo "--- $pkg ---"
  "$PIP" install "$pkg" -q
done
"$PY" -c "import cv2, numpy, shapely, skimage, scipy, matplotlib; print('image/geometry libs import OK')"
echo

echo "=== Step 4: server libraries (one at a time) ==="
for pkg in fastapi "uvicorn[standard]" python-multipart python-dotenv gdown; do
  echo "--- $pkg ---"
  "$PIP" install "$pkg" -q
done
"$PY" -c "import fastapi, uvicorn, dotenv, gdown; print('server libs import OK')"
echo

echo "=== Step 5: pretrained checkpoint ==="
CKPT=vendors/cubicasa5k/model_best_val_loss_var.pkl
if [ -f "$CKPT" ]; then
  echo "$CKPT already present, skipping download"
else
  echo "downloading via gdown (README-documented weights link)..."
  "$PY" -m gdown "1gRB7ez1e4H7a9Y09lLqRuna0luZO5VRK" -O "$CKPT"
  if [ ! -f "$CKPT" ]; then
    echo "gdown download failed - Google Drive sometimes rate-limits scripted"
    echo "downloads of large files. Download it manually from the link in"
    echo "README.md ('Our model weights file can be downloaded here') and"
    echo "place it at: $CKPT"
    exit 1
  fi
fi
echo

echo "=== Step 6: end-to-end smoke test ==="
"$PY" vendors/cubicasa5k/visualize.py
echo

echo "=== Setup complete ==="
echo "Run the server from vendors/cubicasa5k/:"
echo "  ../../.venv/bin/uvicorn server:app --host 0.0.0.0 --port 8000"
echo "First run will auto-generate SEGMENTATION_API_KEY into"
echo "vendors/cubicasa5k/.env and print it once - save it, it won't be"
echo "printed again."
