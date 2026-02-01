"""
LongLive Gradio UI — Standalone web interface for video generation.

Features:
  - Single-prompt video generation
  - Interactive multi-prompt mode (prompt switching at specified frames)
  - Configurable denoising steps
  - Infinity mode (unlimited-length generation via relative RoPE)
  - Video gallery of all generated outputs
  - VRAM profiling and error handling

Usage:
    source /venv/longlive/bin/activate
    PYTHONPATH="$(pwd):$PYTHONPATH" python gradio_ui.py

Opens a browser UI at http://localhost:7860
"""
import glob as globmod
import os
import sys
import tempfile
import time

import gradio as gr
import torch
from omegaconf import OmegaConf
from einops import rearrange
from torchvision.io import write_video

# Ensure repo root is on path
sys.path.insert(0, os.path.dirname(__file__))

from pipeline.interactive_causal_inference import InteractiveCausalInferencePipeline
from utils.misc import set_seed
from utils.memory import gpu, get_cuda_free_memory_gb, DynamicSwapInstaller, log_gpu_memory

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
VIDEO_DIR = "videos"
MAX_SEGMENTS = 6

# ---------------------------------------------------------------------------
# Global pipeline state
# ---------------------------------------------------------------------------
PIPELINE = None
PIPELINE_CONFIG = None
DEVICE = None
LOW_MEMORY = True


def _find_lora_files():
    """Scan for .pt/.safetensors files that could be LoRA checkpoints."""
    lora_dir = "longlive_models/models"
    loras = ["(none)"]
    if os.path.isdir(lora_dir):
        for f in sorted(os.listdir(lora_dir)):
            if f.endswith((".pt", ".safetensors")) and "lora" in f.lower():
                loras.append(os.path.join(lora_dir, f))
    # Also scan a user-facing loras/ directory if it exists
    if os.path.isdir("loras"):
        for f in sorted(os.listdir("loras")):
            if f.endswith((".pt", ".safetensors")):
                loras.append(os.path.join("loras", f))
    return loras


def load_pipeline(
    config_path: str = "configs/longlive_inference_5090.yaml",
    quantization: str = "int8",
    lora_path: str = "longlive_models/models/lora.pt",
    lora_rank: int = 256,
    lora_alpha: int = 256,
):
    """Load or reload the pipeline with the given config."""
    global PIPELINE, PIPELINE_CONFIG, DEVICE

    try:
        # Free previous pipeline
        if PIPELINE is not None:
            del PIPELINE
            torch.cuda.empty_cache()

        config = OmegaConf.load(config_path)
        config.quantization = quantization if quantization != "none" else None

        DEVICE = torch.device("cuda")
        set_seed(config.seed)
        torch.set_grad_enabled(False)

        free = get_cuda_free_memory_gb(DEVICE)
        print(f"[UI] Free VRAM before load: {free:.1f} GB")

        # Use Interactive pipeline — it inherits from Causal so single-prompt works too
        pipeline = InteractiveCausalInferencePipeline(config, device=DEVICE)

        # Load generator checkpoint
        if config.generator_ckpt:
            state_dict = torch.load(config.generator_ckpt, map_location="cpu")
            if "generator" in state_dict or "generator_ema" in state_dict:
                raw = state_dict["generator_ema" if config.use_ema else "generator"]
            elif "model" in state_dict:
                raw = state_dict["model"]
            else:
                return f"ERROR: Generator state dict not found in {config.generator_ckpt}"

            if config.use_ema:
                raw = {k.replace("_fsdp_wrapped_module.", ""): v for k, v in raw.items()}
                pipeline.generator.load_state_dict(raw, strict=False)
            else:
                pipeline.generator.load_state_dict(raw)

        # LoRA — use UI-provided path and rank/alpha, or fall back to config
        lora_enabled = lora_path and lora_path != "(none)"
        pipeline.is_lora_enabled = False

        if lora_enabled:
            from utils.lora_utils import configure_lora_for_model
            import peft

            # Build adapter config from UI values
            adapter_cfg = OmegaConf.create({
                "type": "lora",
                "rank": int(lora_rank),
                "alpha": int(lora_alpha),
                "dropout": 0.0,
                "dtype": "bfloat16",
                "verbose": False,
            })

            print(f"[UI] Applying LoRA (rank={lora_rank}, alpha={lora_alpha})...")
            pipeline.generator.model = configure_lora_for_model(
                pipeline.generator.model,
                model_name="generator",
                lora_config=adapter_cfg,
                is_main_process=True,
            )

            if os.path.isfile(lora_path):
                lora_ckpt = torch.load(lora_path, map_location="cpu")
                if isinstance(lora_ckpt, dict) and "generator_lora" in lora_ckpt:
                    peft.set_peft_model_state_dict(pipeline.generator.model, lora_ckpt["generator_lora"])
                else:
                    peft.set_peft_model_state_dict(pipeline.generator.model, lora_ckpt)
                print(f"[UI] LoRA weights loaded from {lora_path}")
            else:
                print(f"[UI] LoRA adapter initialized (no weights file: {lora_path})")

            pipeline.is_lora_enabled = True
        elif getattr(config, "adapter", None):
            # Fall back to config-defined LoRA if no UI override
            from utils.lora_utils import configure_lora_for_model
            import peft

            print(f"[UI] Applying config LoRA (rank={config.adapter.rank})...")
            pipeline.generator.model = configure_lora_for_model(
                pipeline.generator.model,
                model_name="generator",
                lora_config=config.adapter,
                is_main_process=True,
            )
            cfg_lora_path = getattr(config, "lora_ckpt", None)
            if cfg_lora_path and os.path.isfile(cfg_lora_path):
                lora_ckpt = torch.load(cfg_lora_path, map_location="cpu")
                if isinstance(lora_ckpt, dict) and "generator_lora" in lora_ckpt:
                    peft.set_peft_model_state_dict(pipeline.generator.model, lora_ckpt["generator_lora"])
                else:
                    peft.set_peft_model_state_dict(pipeline.generator.model, lora_ckpt)
                print("[UI] Config LoRA weights loaded")
            pipeline.is_lora_enabled = True

        # Cast to bf16
        pipeline = pipeline.to(dtype=torch.bfloat16)

        # Quantization
        q = getattr(config, "quantization", None)
        if q == "int8":
            from torchao.quantization import quantize_, int8_weight_only
            print("[UI] Applying INT8 quantization...")
            quantize_(pipeline.generator.model, int8_weight_only())
        elif q == "int4":
            from torchao.quantization import quantize_, int4_weight_only
            print("[UI] Applying INT4 quantization...")
            quantize_(pipeline.generator.model, int4_weight_only())

        # Move to device
        DynamicSwapInstaller.install_model(pipeline.text_encoder, device=DEVICE)
        pipeline.generator.to(DEVICE)
        pipeline.vae.to(DEVICE)

        log_gpu_memory("pipeline_loaded", DEVICE)
        PIPELINE = pipeline
        PIPELINE_CONFIG = config

        used = torch.cuda.memory_allocated(DEVICE) / 1024**3
        free = get_cuda_free_memory_gb(DEVICE)
        lora_status = f"LoRA: {os.path.basename(lora_path)} (r={lora_rank}, a={lora_alpha})" if lora_enabled else "LoRA: off"
        return (
            f"Pipeline loaded. VRAM: {used:.1f} GB used, {free:.1f} GB free. "
            f"Quantization: {q or 'none'} | {lora_status}"
        )

    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        return "ERROR: Out of GPU memory. Try a smaller config or enable quantization."
    except FileNotFoundError as e:
        return f"ERROR: File not found — {e}\nMake sure model weights are downloaded."
    except Exception as e:
        import traceback
        traceback.print_exc()
        return f"ERROR: {type(e).__name__}: {e}"


def _setup_pipeline_params(height, width, local_attn_size):
    """Configure pipeline resolution and attention parameters."""
    PIPELINE.frame_seq_length = (height // 16) * (width // 16)
    PIPELINE.latent_h = height // 8
    PIPELINE.latent_w = width // 8
    PIPELINE.local_attn_size = local_attn_size
    PIPELINE.args.model_kwargs.local_attn_size = local_attn_size


def _make_noise(num_frames, height, width):
    """Create noise tensor for generation."""
    return torch.randn(
        [1, num_frames, 16, height // 8, width // 8],
        device=DEVICE,
        dtype=torch.bfloat16,
    )


def _save_video(video, prefix="gen"):
    """Save video tensor to file, return path."""
    video_out = rearrange(video, "b t c h w -> b t h w c").cpu()
    video_out = (255.0 * video_out).to(torch.uint8)
    timestamp = int(time.time())
    path = os.path.join(VIDEO_DIR, f"{prefix}_{timestamp}.mp4")
    write_video(path, video_out[0], fps=16)
    return path


def _cleanup_gpu():
    """Clean up GPU state after generation."""
    try:
        PIPELINE.vae.model.clear_cache()
    except Exception:
        pass
    torch.cuda.empty_cache()


def _vram_stats():
    """Return formatted VRAM stats string."""
    peak_gb = torch.cuda.max_memory_allocated(DEVICE) / 1024**3
    current_gb = torch.cuda.memory_allocated(DEVICE) / 1024**3
    return f"VRAM: {current_gb:.1f} GB current, {peak_gb:.1f} GB peak"


def _validate_common(height, width, num_frames):
    """Validate common generation parameters. Returns error string or None."""
    if PIPELINE is None:
        return "Pipeline not loaded. Click 'Load Model' first."
    if height % 16 != 0 or width % 16 != 0:
        return f"Height ({height}) and width ({width}) must be divisible by 16."
    if num_frames % 3 != 0:
        return f"Number of frames ({num_frames}) must be divisible by 3."
    return None


# ---------------------------------------------------------------------------
# Single-prompt generation
# ---------------------------------------------------------------------------
def generate_single(
    prompt: str,
    height: int,
    width: int,
    num_frames: int,
    local_attn_size: int,
    seed: int,
    denoise_steps: str,
    progress=gr.Progress(track_tqdm=True),
):
    """Generate a video from a single prompt."""
    err = _validate_common(height, width, num_frames)
    if err:
        return None, err
    if not prompt.strip():
        return None, "Please enter a prompt."

    try:
        set_seed(seed)
        _setup_pipeline_params(height, width, local_attn_size)

        # Parse custom denoising steps
        steps = _parse_denoise_steps(denoise_steps)
        if steps:
            PIPELINE.denoising_step_list = steps

        noise = _make_noise(num_frames, height, width)

        t0 = time.time()
        log_gpu_memory("before_single_generate", DEVICE)

        # Call the parent (CausalInferencePipeline) method for single-prompt,
        # since InteractiveCausalInferencePipeline.inference() expects
        # text_prompts_list instead of text_prompts.
        from pipeline.causal_inference import CausalInferencePipeline
        video = CausalInferencePipeline.inference(
            PIPELINE,
            noise=noise,
            text_prompts=[prompt],
            return_latents=False,
            low_memory=LOW_MEMORY,
            profile=False,
        )

        elapsed = time.time() - t0
        fps_gen = num_frames / elapsed
        log_gpu_memory("after_single_generate", DEVICE)

        path = _save_video(video, prefix="single")
        _cleanup_gpu()

        stats = (
            f"Generated {num_frames} frames at {height}x{width} in {elapsed:.1f}s "
            f"({fps_gen:.1f} gen-FPS) | {_vram_stats()} | Steps: {steps or 'default'}"
        )
        return path, stats

    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        used = torch.cuda.memory_allocated(DEVICE) / 1024**3
        return None, (
            f"ERROR: Out of GPU memory (was using {used:.1f} GB). "
            f"Try reducing resolution, frame count, or local attention size."
        )
    except Exception as e:
        import traceback
        traceback.print_exc()
        _cleanup_gpu()
        return None, f"ERROR: {type(e).__name__}: {e}"


# ---------------------------------------------------------------------------
# Interactive multi-prompt generation
# ---------------------------------------------------------------------------
def generate_interactive(
    seg1, seg2, seg3, seg4, seg5, seg6,
    num_segments: int,
    switch_indices_str: str,
    height: int,
    width: int,
    num_frames: int,
    local_attn_size: int,
    seed: int,
    denoise_steps: str,
    progress=gr.Progress(track_tqdm=True),
):
    """Generate a video with prompt switching at specified frame indices."""
    err = _validate_common(height, width, num_frames)
    if err:
        return None, err

    # Collect active segment prompts
    all_segs = [seg1, seg2, seg3, seg4, seg5, seg6]
    num_seg = int(num_segments)
    prompts = []
    for i in range(num_seg):
        p = all_segs[i].strip() if all_segs[i] else ""
        if not p:
            return None, f"Segment {i+1} prompt is empty."
        prompts.append(p)

    # Parse switch frame indices
    switch_indices = _parse_switch_indices(switch_indices_str, num_seg, num_frames)
    if isinstance(switch_indices, str):
        return None, switch_indices  # error message

    # Build text_prompts_list: List[List[str]] — each segment is [prompt] for batch=1
    text_prompts_list = [[p] for p in prompts]

    try:
        set_seed(seed)
        _setup_pipeline_params(height, width, local_attn_size)

        steps = _parse_denoise_steps(denoise_steps)
        if steps:
            PIPELINE.denoising_step_list = steps

        noise = _make_noise(num_frames, height, width)

        t0 = time.time()
        log_gpu_memory("before_interactive_generate", DEVICE)

        video = PIPELINE.inference(
            noise=noise,
            text_prompts_list=text_prompts_list,
            switch_frame_indices=switch_indices,
            return_latents=False,
            low_memory=LOW_MEMORY,
        )

        elapsed = time.time() - t0
        fps_gen = num_frames / elapsed
        log_gpu_memory("after_interactive_generate", DEVICE)

        path = _save_video(video, prefix="interactive")
        _cleanup_gpu()

        stats = (
            f"Interactive: {num_seg} segments, {num_frames} frames at {height}x{width} in {elapsed:.1f}s "
            f"({fps_gen:.1f} gen-FPS) | Switches at {switch_indices} | {_vram_stats()}"
        )
        return path, stats

    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        used = torch.cuda.memory_allocated(DEVICE) / 1024**3
        return None, (
            f"ERROR: Out of GPU memory (was using {used:.1f} GB). "
            f"Try reducing resolution, frame count, or local attention size."
        )
    except Exception as e:
        import traceback
        traceback.print_exc()
        _cleanup_gpu()
        return None, f"ERROR: {type(e).__name__}: {e}"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _parse_denoise_steps(steps_str: str):
    """Parse denoising steps string like '1000, 750, 500, 250'. Returns list or None for default."""
    if not steps_str or not steps_str.strip() or steps_str.strip().lower() == "default":
        return None
    try:
        return [int(x.strip()) for x in steps_str.split(",") if x.strip()]
    except ValueError:
        return None


def _parse_switch_indices(indices_str: str, num_segments: int, num_frames: int):
    """Parse switch indices or auto-calculate evenly spaced ones.
    Returns list of ints or error string.
    """
    expected = num_segments - 1
    if expected == 0:
        return []

    if not indices_str or not indices_str.strip() or indices_str.strip().lower() == "auto":
        # Auto-calculate: evenly space switch points across the total frames
        step = num_frames // num_segments
        indices = [step * (i + 1) for i in range(expected)]
        # Ensure indices align to num_frame_per_block (3)
        indices = [(idx // 3) * 3 for idx in indices]
        return indices

    try:
        indices = [int(x.strip()) for x in indices_str.split(",") if x.strip()]
    except ValueError:
        return "ERROR: Switch indices must be comma-separated integers (e.g. '40, 80, 120') or 'auto'."

    if len(indices) != expected:
        return f"ERROR: Expected {expected} switch indices for {num_segments} segments, got {len(indices)}."

    for idx in indices:
        if idx < 0 or idx >= num_frames:
            return f"ERROR: Switch index {idx} is out of range [0, {num_frames})."

    return indices


def calc_auto_indices(num_segments, num_frames):
    """Calculate and display auto switch indices."""
    num_seg = int(num_segments)
    num_f = int(num_frames)
    expected = num_seg - 1
    if expected <= 0:
        return "No switches needed for 1 segment"
    step = num_f // num_seg
    indices = [(step * (i + 1) // 3) * 3 for i in range(expected)]
    return ", ".join(str(i) for i in indices)


def update_segment_visibility(num_segments):
    """Return visibility updates for segment textboxes."""
    n = int(num_segments)
    return [gr.update(visible=(i < n)) for i in range(MAX_SEGMENTS)]


def refresh_gallery():
    """Return list of video files sorted by modification time (newest first)."""
    files = globmod.glob(os.path.join(VIDEO_DIR, "*.mp4"))
    files.sort(key=os.path.getmtime, reverse=True)
    return files


# ---------------------------------------------------------------------------
# Gradio interface
# ---------------------------------------------------------------------------
def build_ui():
    with gr.Blocks(title="LongLive — Video Generation") as demo:
        gr.Markdown(
            "# LongLive Video Generation\n"
            "NVIDIA's real-time long-form video generator on RTX 5090. "
            "Supports single-prompt, interactive multi-prompt, and configurable denoising."
        )

        # ── Model Loading (always visible) ────────────────────────────
        with gr.Row():
            with gr.Column(scale=2):
                gr.Markdown("### Model")
                with gr.Row():
                    config_path = gr.Dropdown(
                        choices=[
                            "configs/longlive_inference_5090.yaml",
                            "configs/longlive_inference_5090_fullres.yaml",
                            "configs/longlive_inference.yaml",
                        ],
                        value="configs/longlive_inference_5090_fullres.yaml",
                        label="Config",
                    )
                    quant_mode = gr.Radio(
                        choices=["int8", "int4", "none"],
                        value="int8",
                        label="Quantization",
                    )
            with gr.Column(scale=2):
                gr.Markdown("### LoRA")
                lora_choices = _find_lora_files()
                default_lora = "longlive_models/models/lora.pt" if "longlive_models/models/lora.pt" in lora_choices else lora_choices[0]
                lora_path = gr.Dropdown(
                    choices=lora_choices,
                    value=default_lora,
                    label="LoRA Checkpoint",
                    allow_custom_value=True,
                    info="Select a LoRA file, paste a path, or '(none)' to disable. Drop .pt files in loras/ to list them here.",
                )
                with gr.Row():
                    lora_rank = gr.Number(value=256, label="Rank", precision=0, info="Must match the LoRA file's rank")
                    lora_alpha = gr.Number(value=256, label="Alpha", precision=0, info="Scaling factor (typically = rank)")

        with gr.Row():
            load_btn = gr.Button("Load Model", variant="primary", size="lg")
            load_status = gr.Textbox(label="Status", interactive=False, lines=2, scale=3)

        load_btn.click(load_pipeline, inputs=[config_path, quant_mode, lora_path, lora_rank, lora_alpha], outputs=[load_status])

        # ── Shared generation controls ────────────────────────────────
        gr.Markdown("---")
        gr.Markdown("### Resolution & Generation Settings")
        with gr.Row():
            height = gr.Slider(160, 480, value=480, step=16, label="Height")
            width = gr.Slider(160, 832, value=832, step=16, label="Width")
            num_frames = gr.Slider(9, 600, value=81, step=3, label="Frames")
        with gr.Row():
            local_attn = gr.Slider(4, 24, value=8, step=1, label="Local Attn Size")
            seed = gr.Number(value=0, label="Seed", precision=0)
            denoise_steps = gr.Textbox(
                value="1000, 750, 500, 250",
                label="Denoising Steps",
                info="Comma-separated timesteps or 'default'. More steps = higher quality, slower.",
            )

        # Quick presets
        with gr.Row():
            def preset_conservative():
                return 320, 576, 81, 8
            def preset_fullres():
                return 480, 832, 81, 8
            def preset_long():
                return 480, 832, 120, 12
            def preset_max():
                return 480, 832, 240, 12

            gr.Markdown("**Presets:**")
            btn_cons = gr.Button("320x576 / 81f", size="sm")
            btn_full = gr.Button("480x832 / 81f", size="sm")
            btn_long = gr.Button("480x832 / 120f", size="sm")
            btn_max = gr.Button("480x832 / 240f", size="sm")

            btn_cons.click(preset_conservative, outputs=[height, width, num_frames, local_attn])
            btn_full.click(preset_fullres, outputs=[height, width, num_frames, local_attn])
            btn_long.click(preset_long, outputs=[height, width, num_frames, local_attn])
            btn_max.click(preset_max, outputs=[height, width, num_frames, local_attn])

        gr.Markdown("---")

        # ── Tabbed generation modes ───────────────────────────────────
        with gr.Tabs():
            # ── Tab 1: Single Prompt ──────────────────────────────────
            with gr.TabItem("Single Prompt"):
                with gr.Row():
                    with gr.Column(scale=1):
                        single_prompt = gr.Textbox(
                            label="Prompt",
                            placeholder="A serene ocean sunset with gentle waves, golden light reflecting on the water surface. Cinematic wide shot.",
                            lines=4,
                        )
                        single_btn = gr.Button("Generate Video", variant="primary")
                    with gr.Column(scale=1):
                        single_video = gr.Video(label="Generated Video", autoplay=True)
                        single_stats = gr.Textbox(label="Stats", interactive=False)

                single_btn.click(
                    generate_single,
                    inputs=[single_prompt, height, width, num_frames, local_attn, seed, denoise_steps],
                    outputs=[single_video, single_stats],
                )

            # ── Tab 2: Interactive Multi-Prompt ───────────────────────
            with gr.TabItem("Interactive (Multi-Prompt)"):
                gr.Markdown(
                    "Define multiple prompt segments. The video will smoothly transition between prompts "
                    "at the specified frame indices using KV-cache recaching for coherent transitions.\n\n"
                    "**Tips:** Keep character/setting descriptions consistent across segments. "
                    "Change actions and camera angles between segments for best results."
                )

                with gr.Row():
                    with gr.Column(scale=1):
                        num_segments = gr.Slider(
                            2, MAX_SEGMENTS, value=3, step=1,
                            label="Number of Segments",
                        )
                        switch_indices = gr.Textbox(
                            value="auto",
                            label="Switch Frame Indices",
                            info="Comma-separated frame numbers where prompts switch, or 'auto' for even spacing.",
                        )
                        auto_preview = gr.Textbox(
                            label="Auto-calculated indices",
                            interactive=False,
                        )

                        # Segment prompt textboxes
                        seg_boxes = []
                        for i in range(MAX_SEGMENTS):
                            visible = i < 3  # default 3 segments visible
                            seg_boxes.append(
                                gr.Textbox(
                                    label=f"Segment {i+1}",
                                    placeholder=f"Describe what happens in segment {i+1}...",
                                    lines=3,
                                    visible=visible,
                                )
                            )

                        interactive_btn = gr.Button("Generate Interactive Video", variant="primary")

                    with gr.Column(scale=1):
                        interactive_video = gr.Video(label="Generated Video", autoplay=True)
                        interactive_stats = gr.Textbox(label="Stats", interactive=False)

                # Update segment visibility when slider changes
                num_segments.change(
                    update_segment_visibility,
                    inputs=[num_segments],
                    outputs=seg_boxes,
                )

                # Auto-preview switch indices
                for trigger in [num_segments, num_frames]:
                    trigger.change(
                        calc_auto_indices,
                        inputs=[num_segments, num_frames],
                        outputs=[auto_preview],
                    )

                interactive_btn.click(
                    generate_interactive,
                    inputs=[*seg_boxes, num_segments, switch_indices, height, width, num_frames, local_attn, seed, denoise_steps],
                    outputs=[interactive_video, interactive_stats],
                )

            # ── Tab 3: Video Gallery ──────────────────────────────────
            with gr.TabItem("Gallery"):
                gr.Markdown("Previously generated videos (newest first).")
                refresh_btn = gr.Button("Refresh Gallery")
                gallery_dropdown = gr.Dropdown(
                    choices=refresh_gallery(),
                    label="Select Video",
                    interactive=True,
                )
                gallery_player = gr.Video(label="Preview", autoplay=True)

                def on_gallery_select(path):
                    if path and os.path.isfile(path):
                        return path
                    return None

                refresh_btn.click(
                    lambda: gr.update(choices=refresh_gallery()),
                    outputs=[gallery_dropdown],
                )
                gallery_dropdown.change(on_gallery_select, inputs=[gallery_dropdown], outputs=[gallery_player])

        # ── Prompt Writing Guide ──────────────────────────────────────
        with gr.Accordion("Prompt Writing Guide", open=False):
            gr.Markdown(
                """
**LongLive works best with detailed, cinematic scene descriptions.** Include:

- **Subject**: Physical appearance, clothing, distinguishing features
- **Action**: What the subject is doing, with specific movements
- **Setting**: Environment, lighting, background details
- **Camera**: Shot type (wide shot, close-up, medium), camera movement
- **Consistency**: For multi-prompt, repeat character descriptions across segments

**Example (single):**
> A young woman with long dark hair wearing a red sundress walks along a sandy beach at golden hour.
> Gentle waves lap at her feet as she looks toward the horizon. The warm sunset light creates long shadows.
> Cinematic wide shot tracking left to right.

**Example (multi-prompt segment 1):**
> A male poker player in his late 30s, short dark hair, light stubble, wearing a navy blazer over
> a charcoal tee, sits at a well-lit casino poker table. He tightly grips his cards with a tense expression.
> Wide shot to medium close-up.

**Example (multi-prompt segment 2):**
> The same male player flicks his cards onto the felt and leans back celebrating with arms spread wide.
> The dealer continues dealing as multicolored chips crowd the surface. Wide shot to medium close-up.
"""
            )

    return demo


if __name__ == "__main__":
    os.makedirs(VIDEO_DIR, exist_ok=True)
    demo = build_ui()
    demo.launch(server_name="0.0.0.0", server_port=7860, theme=gr.themes.Soft())
