#!/usr/bin/env bash
# LongLive UI — Launch the Gradio web interface
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
VENV_DIR="$SCRIPT_DIR/venv"

if [ ! -d "$VENV_DIR" ]; then
    echo "Virtual environment not found. Run ./setup.sh first."
    exit 1
fi

source "$VENV_DIR/bin/activate"
export PYTHONPATH="$SCRIPT_DIR:$PYTHONPATH"

echo "Starting LongLive UI at http://localhost:7860 ..."
python3 "$SCRIPT_DIR/gradio_ui.py" "$@"
