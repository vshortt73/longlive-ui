#!/usr/bin/env bash
# LongLive UI — One-command setup
# Creates venv, installs dependencies, downloads model weights.
set -euo pipefail

VENV_DIR="./venv"
WAN_MODEL_DIR="./wan_models"
LONGLIVE_MODEL_DIR="./longlive_models"

echo "============================================"
echo "  LongLive UI — Setup"
echo "============================================"

# ── Prerequisites ─────────────────────────────────────────────
echo ""
echo "[1/6] Checking prerequisites..."

if ! command -v python3 &>/dev/null; then
    echo "ERROR: python3 not found. Install Python 3.10+."
    exit 1
fi

PYTHON_VER=$(python3 -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')
echo "  Python: $PYTHON_VER"

if ! command -v nvidia-smi &>/dev/null; then
    echo "ERROR: nvidia-smi not found. NVIDIA GPU + drivers required."
    exit 1
fi

GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
GPU_MEM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader | head -1)
echo "  GPU: $GPU_NAME ($GPU_MEM)"

# ── Virtual environment ──────────────────────────────────────
echo ""
echo "[2/6] Creating virtual environment..."
if [ ! -d "$VENV_DIR" ]; then
    python3 -m venv "$VENV_DIR"
    echo "  Created $VENV_DIR"
else
    echo "  $VENV_DIR already exists, reusing"
fi

source "$VENV_DIR/bin/activate"

# ── PyTorch ──────────────────────────────────────────────────
echo ""
echo "[3/6] Installing PyTorch 2.8.0 + CUDA 12.8..."
pip install --upgrade pip
pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128

# ── Python dependencies ──────────────────────────────────────
echo ""
echo "[4/6] Installing Python dependencies..."
pip install -r requirements.txt

# ── flash-attn (build from source) ──────────────────────────
echo ""
echo "[5/6] Building flash-attn from source (this takes a few minutes)..."
if python3 -c "import flash_attn" 2>/dev/null; then
    echo "  flash-attn already installed, skipping"
else
    pip install flash-attn --no-build-isolation
fi

# ── Model weights ────────────────────────────────────────────
echo ""
echo "[6/6] Downloading model weights..."

# Wan2.1-T2V-1.3B base model
if [ ! -d "$WAN_MODEL_DIR/Wan2.1-T2V-1.3B" ]; then
    echo "  Downloading Wan2.1-T2V-1.3B (~5 GB)..."
    python3 -c "
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id='Wan-AI/Wan2.1-T2V-1.3B',
    local_dir='$WAN_MODEL_DIR/Wan2.1-T2V-1.3B',
    local_dir_use_symlinks=False,
)
print('  Wan2.1-T2V-1.3B downloaded')
"
else
    echo "  Wan2.1-T2V-1.3B already present"
fi

# LongLive-1.3B checkpoints
if [ ! -d "$LONGLIVE_MODEL_DIR" ]; then
    echo "  Downloading LongLive-1.3B checkpoints (~6 GB)..."
    python3 -c "
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id='NVlabs/LongLive-1.3B',
    local_dir='$LONGLIVE_MODEL_DIR',
    local_dir_use_symlinks=False,
)
print('  LongLive-1.3B downloaded')
"
else
    echo "  LongLive-1.3B already present"
fi

# ── Output directories ───────────────────────────────────────
mkdir -p videos loras

echo ""
echo "============================================"
echo "  Setup complete!"
echo ""
echo "  To start the UI:"
echo "    ./run.sh"
echo ""
echo "  Then open http://localhost:7860"
echo "============================================"
