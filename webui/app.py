"""DeepFace Gradio Web UI.

Launch:
    python webui/app.py
    # or
    python webui/app.py --port 7860 --share
"""
from __future__ import annotations

import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import gradio as gr
from rich.console import Console

console = Console()


def run_photo_swap(
    source_image,
    input_video,
    enhancer_choice,
    fidelity_weight,
    temporal_enabled,
    frame_limit_str,
    progress=gr.Progress(),
):
    """Gradio handler for photo swap tab."""
    if source_image is None:
        return None, "Error: Please upload a source face image."
    if input_video is None:
        return None, "Error: Please upload an input video."

    from src.core.config import Config
    from src.pipeline.photo_pipeline import PhotoPipeline

    cfg = Config.from_yaml("configs/default.yaml") if os.path.exists("configs/default.yaml") else Config()
    cfg.mode = "photo"
    cfg.face_enhancement.model = enhancer_choice
    cfg.face_enhancement.fidelity_weight = float(fidelity_weight)
    cfg.temporal.enabled = temporal_enabled

    if frame_limit_str.strip():
        try:
            cfg.video.frame_limit = int(frame_limit_str.strip())
        except ValueError:
            pass

    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
        output_path = tmp.name

    try:
        progress(0, desc="Starting pipeline...")
        pipeline = PhotoPipeline(cfg)
        result = pipeline.run(
            source_image_path=source_image,
            input_video_path=input_video,
            output_video_path=output_path,
        )
        return result, f"Done! Output: {result}"
    except Exception as e:
        return None, f"Error: {e}"


def run_anime_swap(
    anime_image,
    input_video,
    ip_adapter_scale,
    num_steps,
    enhancer_choice,
    frame_limit_str,
    progress=gr.Progress(),
):
    """Gradio handler for anime swap tab."""
    if anime_image is None:
        return None, None, "Error: Please upload an anime character image."
    if input_video is None:
        return None, None, "Error: Please upload an input video."

    from src.core.config import Config
    from src.pipeline.anime_pipeline import AnimePipeline

    cfg = Config.from_yaml("configs/default.yaml") if os.path.exists("configs/default.yaml") else Config()
    cfg.mode = "anime"
    cfg.anime.ip_adapter_scale = float(ip_adapter_scale)
    cfg.anime.num_inference_steps = int(num_steps)
    cfg.face_enhancement.model = enhancer_choice

    if frame_limit_str.strip():
        try:
            cfg.video.frame_limit = int(frame_limit_str.strip())
        except ValueError:
            pass

    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
        output_path = tmp.name

    try:
        progress(0, desc="Humanizing anime character...")
        pipeline = AnimePipeline(cfg)
        result = pipeline.run(
            anime_image_path=anime_image,
            input_video_path=input_video,
            output_video_path=output_path,
            save_humanized=True,
        )

        # Return humanized face preview if available
        humanized_preview = None
        humanized_dir = cfg.get_output_dir() / "humanized"
        if humanized_dir.exists():
            previews = sorted(humanized_dir.glob("*.png"))
            if previews:
                humanized_preview = str(previews[-1])

        return humanized_preview, result, f"Done! Output: {result}"
    except Exception as e:
        return None, None, f"Error: {e}"


def build_ui() -> gr.Blocks:
    with gr.Blocks(title="DeepFace", theme=gr.themes.Soft()) as demo:
        gr.Markdown(
            "# DeepFace - Video Face Replacement\n"
            "Replace faces in videos with a reference photo, or use an anime character."
        )

        with gr.Tabs():
            # ── Tab 1: Photo Swap ──────────────────────────────────
            with gr.TabItem("Photo Swap"):
                gr.Markdown("**Mode A**: Replace video faces with a reference person photo.")

                with gr.Row():
                    with gr.Column(scale=1):
                        source_img = gr.Image(
                            label="Source Face Image",
                            type="filepath",
                            image_mode="RGB",
                        )
                        input_vid = gr.Video(label="Input Video")

                    with gr.Column(scale=1):
                        with gr.Group():
                            gr.Markdown("**Settings**")
                            enhancer = gr.Dropdown(
                                ["codeformer", "gfpgan", "none"],
                                value="codeformer",
                                label="Face Enhancer",
                            )
                            fidelity = gr.Slider(
                                0.0, 1.0, value=0.7, step=0.05,
                                label="Fidelity Weight (CodeFormer only)\n0=max enhance, 1=max fidelity",
                            )
                            temporal = gr.Checkbox(value=True, label="Enable Temporal Smoothing")
                            frame_limit = gr.Textbox(
                                value="",
                                label="Frame Limit (leave empty for full video, e.g. '30' for testing)",
                                placeholder="30",
                            )

                        swap_btn = gr.Button("Start Swap", variant="primary")
                        status_out = gr.Textbox(label="Status", interactive=False)

                output_vid = gr.Video(label="Output Video")

                swap_btn.click(
                    run_photo_swap,
                    inputs=[source_img, input_vid, enhancer, fidelity, temporal, frame_limit],
                    outputs=[output_vid, status_out],
                )

            # ── Tab 2: Anime Swap ──────────────────────────────────
            with gr.TabItem("Anime Swap"):
                gr.Markdown(
                    "**Mode B**: Anime character → realistic humanization → video face swap.\n\n"
                    "> Requires 5070 Ti or 4090 (16GB+ VRAM) for SDXL humanization."
                )

                with gr.Row():
                    with gr.Column(scale=1):
                        anime_img = gr.Image(
                            label="Anime Character Image",
                            type="filepath",
                            image_mode="RGB",
                        )
                        input_vid2 = gr.Video(label="Input Video")

                    with gr.Column(scale=1):
                        with gr.Group():
                            gr.Markdown("**Settings**")
                            ip_scale = gr.Slider(
                                0.1, 1.0, value=0.8, step=0.05,
                                label="Identity Strength (IP-Adapter scale)",
                            )
                            steps = gr.Slider(
                                10, 50, value=30, step=5,
                                label="Inference Steps (more = better quality, slower)",
                            )
                            enhancer2 = gr.Dropdown(
                                ["codeformer", "gfpgan", "none"],
                                value="codeformer",
                                label="Face Enhancer",
                            )
                            frame_limit2 = gr.Textbox(
                                value="",
                                label="Frame Limit",
                                placeholder="30",
                            )

                        anime_btn = gr.Button("Start Anime Swap", variant="primary")
                        status_out2 = gr.Textbox(label="Status", interactive=False)

                with gr.Row():
                    humanized_preview = gr.Image(label="Humanized Face Preview", type="filepath")
                    output_vid2 = gr.Video(label="Output Video")

                anime_btn.click(
                    run_anime_swap,
                    inputs=[anime_img, input_vid2, ip_scale, steps, enhancer2, frame_limit2],
                    outputs=[humanized_preview, output_vid2, status_out2],
                )

            # ── Tab 3: Settings Info ───────────────────────────────
            with gr.TabItem("Info"):
                gr.Markdown(
                    "## CLI Usage\n\n"
                    "```bash\n"
                    "# Photo mode\n"
                    "python -m cli.main swap --source ref.jpg --video input.mp4\n\n"
                    "# Anime mode\n"
                    "python -m cli.main swap --mode anime --anime-source char.png --video input.mp4\n\n"
                    "# Testing (first 30 frames only)\n"
                    "python -m cli.main swap --source ref.jpg --video input.mp4 --frame-limit 30 --no-enhance\n\n"
                    "# Download models\n"
                    "python -m cli.main download --model all\n"
                    "```\n\n"
                    "## GPU Requirements\n"
                    "- **Photo mode**: RTX 3050 4GB+ (Mode A only)\n"
                    "- **Anime mode**: RTX 5070 Ti / RTX 4090 (16GB+ VRAM needed for SDXL)\n"
                    "- **8x RTX 4090**: Use `configs/multigpu.yaml` for parallel inference\n"
                )

    return demo


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true")
    parser.add_argument("--host", default="127.0.0.1")
    args = parser.parse_args()

    demo = build_ui()
    demo.launch(
        server_name=args.host,
        server_port=args.port,
        share=args.share,
    )
