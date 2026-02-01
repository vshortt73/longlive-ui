# LongLive UI

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-green.svg)](https://python.org)

A Gradio web interface for [NVIDIA LongLive](https://github.com/NVlabs/LongLive), optimized for consumer GPUs. Generate long-form videos from text prompts with real-time causal inference, interactive prompt switching, and INT8/INT4 quantization — all from a browser UI.

![LongLive generates temporally coherent long-form videos using causal diffusion with KV-cache reuse](https://img.shields.io/badge/LongLive-Causal_Video_Gen-orange)

## Features

- **Single-prompt generation** — describe a scene, get a video
- **Interactive multi-prompt** — switch prompts mid-generation at specified frames with KV-cache recaching for smooth transitions
- **INT8 / INT4 quantization** — via torchao, halves (or quarters) model VRAM with minimal quality loss
- **LoRA hot-swap** — load custom LoRA checkpoints from the UI, configure rank/alpha
- **Configurable resolution** — 160×160 to 480×832, any multiple of 16
- **Adjustable denoising steps** — trade quality for speed
- **Resolution presets** — one-click 320×576 (fast), 480×832 (default), 480×832×120f, 480×832×240f
- **Video gallery** — browse all generated videos in the UI
- **VRAM profiling** — real-time memory stats after each generation

## Benchmarks (RTX 5090 32GB, INT8)

| Config | Resolution | Frames | Denoise Steps | Peak VRAM | Time | Gen-FPS |
|--------|-----------|--------|---------------|-----------|------|---------|
| 5090 conservative | 320×576 | 81 | 4 | 15.8 GB | 19.7s | 4.1 |
| 5090 fullres | 480×832 | 81 | 4 | 17.7 GB | 44.1s | 1.8 |
| 5090 fullres | 480×832 | 120 | 4 | 17.9 GB | 63.2s | 1.9 |
| 5090 fullres | 480×832 | 240 | 4 | 18.1 GB | 125.8s | 1.9 |

## Quick Start

```bash
git clone https://github.com/vshortt73/longlive-ui.git
cd longlive-ui
./setup.sh    # Creates venv, installs deps, downloads models (~11 GB)
./run.sh      # Opens UI at http://localhost:7860
```

## Prerequisites

- **GPU**: NVIDIA with 24GB+ VRAM (tested on RTX 5090 32GB, should work on RTX 3090/4090 with INT8)
- **CUDA**: 12.x with compatible drivers
- **Python**: 3.10+
- **OS**: Linux (tested on Ubuntu)
- **Disk**: ~15 GB for models + dependencies

## Manual Setup (Alternative to setup.sh)

```bash
# 1. Create and activate venv
python3 -m venv venv
source venv/bin/activate

# 2. Install PyTorch with CUDA 12.8
pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128

# 3. Install dependencies
pip install -r requirements.txt

# 4. Build flash-attn from source
pip install flash-attn --no-build-isolation

# 5. Download Wan2.1-T2V-1.3B base model
python3 -c "
from huggingface_hub import snapshot_download
snapshot_download('Wan-AI/Wan2.1-T2V-1.3B', local_dir='wan_models/Wan2.1-T2V-1.3B')
"

# 6. Download LongLive-1.3B checkpoints
python3 -c "
from huggingface_hub import snapshot_download
snapshot_download('NVlabs/LongLive-1.3B', local_dir='longlive_models')
"

# 7. Create output directories
mkdir -p videos loras

# 8. Launch
PYTHONPATH="$(pwd):$PYTHONPATH" python3 gradio_ui.py
```

## Usage

### Loading the Model

1. Open `http://localhost:7860` in your browser
2. Select a **Config** preset (start with `longlive_inference_5090_fullres.yaml`)
3. Choose **Quantization** (`int8` recommended for 24-32GB GPUs)
4. Optionally select a **LoRA checkpoint**
5. Click **Load Model** — wait for the status message

### Single-Prompt Generation

1. Switch to the **Single Prompt** tab
2. Write a detailed scene description (see Prompt Tips below)
3. Adjust resolution, frames, and denoising steps as needed
4. Click **Generate Video**

### Interactive Multi-Prompt

1. Switch to the **Interactive (Multi-Prompt)** tab
2. Set the number of segments (2-6)
3. Write a prompt for each segment — keep character/setting descriptions consistent
4. Set switch indices to `auto` for even spacing, or specify exact frame numbers
5. Click **Generate Interactive Video**

### LoRA

Drop `.pt` or `.safetensors` LoRA files into the `loras/` directory. They'll appear in the LoRA dropdown on next page load. Make sure rank/alpha match the LoRA file's training configuration.

## Prompt Tips

LongLive uses a T5 text encoder. Standard diffusion weighting syntax `(word:1.5)` does **not** work. Instead:

- Write detailed, natural-language scene descriptions
- Include: **subject** (appearance, clothing), **action** (specific movements), **setting** (environment, lighting), **camera** (shot type, movement)
- For multi-prompt: repeat character descriptions across segments, change only actions/camera
- Longer prompts generally work better than short ones

**Example:**
> A young woman with long dark hair wearing a red sundress walks along a sandy beach at golden hour. Gentle waves lap at her feet as she looks toward the horizon. The warm sunset light creates long shadows on the wet sand. Cinematic wide shot tracking left to right.

## Config Reference

| Config File | Resolution | Attn Window | Notes |
|------------|-----------|-------------|-------|
| `longlive_inference_5090.yaml` | 320×576 | 8 | Conservative, ~16 GB VRAM |
| `longlive_inference_5090_fullres.yaml` | 480×832 | 8 | Full resolution, ~18 GB VRAM |
| `longlive_inference.yaml` | 480×832 | 12 | Upstream default, needs ~22+ GB |
| `longlive_interactive_inference.yaml` | 480×832 | 12 | Interactive mode upstream default |

Key YAML parameters:
- `height` / `width` — output resolution (must be divisible by 16)
- `model_kwargs.local_attn_size` — KV-cache attention window (lower = less VRAM)
- `num_output_frames` — number of frames to generate (must be divisible by 3)
- `quantization` — `int8`, `int4`, or omit for none
- `denoising_step_list` — timestep schedule (more steps = higher quality, slower)

## CLI Inference (No UI)

The repo also includes command-line inference scripts:

```bash
# Single-prompt (reads prompts from a text file)
source venv/bin/activate
PYTHONPATH="$(pwd):$PYTHONPATH" python inference.py --config_path configs/longlive_inference_5090_fullres.yaml

# Interactive multi-prompt (reads prompts from a JSONL file)
PYTHONPATH="$(pwd):$PYTHONPATH" python interactive_inference.py --config_path configs/longlive_interactive_inference.yaml
```

## Modifications from Upstream

This repo is a derivative work of [NVlabs/LongLive](https://github.com/NVlabs/LongLive) (Apache 2.0). The following files were modified:

| File | Changes |
|------|---------|
| `pipeline/causal_inference.py` | Dynamic resolution support (frame_seq_length computed from config height/width instead of hardcoded), KV-cache size computed from local_attn_size × frame_seq_length, VRAM profiling hooks |
| `inference.py` | INT8/INT4 quantization support via torchao, dynamic latent dimensions from config, LoRA loading, VRAM profiling |
| `interactive_inference.py` | Same quantization/LoRA/resolution changes as inference.py |
| `pipeline/__init__.py` | Trimmed to inference-only exports (training pipelines removed) |

**New files** (not present in upstream):
- `gradio_ui.py` — Gradio web interface
- `configs/longlive_inference_5090.yaml` — RTX 5090 conservative config
- `configs/longlive_inference_5090_fullres.yaml` — RTX 5090 full-resolution config
- `setup.sh` / `run.sh` — Setup and launch scripts

All other files (`wan/`, `utils/`, `example/`, upstream configs) are unmodified from the original repository.

## Credits

- **[LongLive](https://github.com/NVlabs/LongLive)** by NVlabs — the underlying causal video generation framework
- **[Wan2.1](https://github.com/Wan-Video/Wan2.1)** — the base T2V diffusion model
- **[Self-Forcing](https://github.com/guandeh17/Self-Forcing)** — the self-forcing training methodology

### Citation

```bibtex
@article{yin2025longlive,
  title={LongLive: Real-Time Streaming of Long-Form Generated Videos},
  author={Yin, Tianwei and Gharbi, Micha{\"e}l and Park, Taesung and Zhang, Richard and Shechtman, Eli and Durand, Fr{\'e}do and Freeman, William T},
  journal={arXiv preprint arXiv:2506.08305},
  year={2025}
}
```

## License

This project is licensed under the Apache License 2.0 — see [LICENSE](LICENSE) for details.

The original LongLive code is copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES, licensed under Apache 2.0.
