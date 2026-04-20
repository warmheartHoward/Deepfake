"""DeepFace CLI entry point.

Usage examples:
    # Photo mode (basic):
    python -m cli.main swap --source ref.jpg --video input.mp4

    # Photo mode with custom config:
    python -m cli.main swap --source ref.jpg --video input.mp4 --output out.mp4 \
        --config configs/default.yaml --frame-limit 30

    # Anime mode:
    python -m cli.main swap --mode anime --anime-source char.png --video input.mp4

    # Show GPU info:
    python -m cli.main info
"""
from __future__ import annotations

import os
import sys

# Ensure project root is on sys.path
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import click
from rich.console import Console

console = Console()


@click.group()
def cli():
    """DeepFace - High-quality local video face replacement."""
    pass


@cli.command()
@click.option("--source", "-s", default=None, help="Reference face image path (Mode A)")
@click.option("--anime-source", "-a", default=None, help="Anime character image path (Mode B)")
@click.option("--video", "-v", required=True, help="Input video path")
@click.option("--output", "-o", default=None, help="Output video path (auto-generated if omitted)")
@click.option("--mode", "-m", default=None, type=click.Choice(["photo", "anime"]),
              help="Pipeline mode (default: photo)")
@click.option("--config", "-c", default="configs/default.yaml", show_default=True,
              help="Path to config YAML file")
@click.option("--frame-limit", "-n", default=None, type=int,
              help="Limit frames processed (for testing)")
@click.option("--enhancer", default=None, type=click.Choice(["codeformer", "gfpgan", "none"]),
              help="Face enhancer override")
@click.option("--no-enhance", is_flag=True, default=False, help="Disable face enhancement")
@click.option("--no-temporal", is_flag=True, default=False, help="Disable temporal smoothing")
@click.option("--gpu", default=None, type=int, help="GPU device ID override")
def swap(
    source, anime_source, video, output, mode, config,
    frame_limit, enhancer, no_enhance, no_temporal, gpu,
):
    """Run face swap pipeline on a video."""
    from src.core.config import Config

    # Load config
    if os.path.exists(config):
        cfg = Config.from_yaml(config)
    else:
        console.print(f"[yellow]Config not found: {config}, using defaults[/yellow]")
        cfg = Config()

    # Apply CLI overrides
    if mode:
        cfg.mode = mode
    if source:
        cfg.source_image = source
    if anime_source:
        cfg.anime_image = anime_source
        if not mode:
            cfg.mode = "anime"
    if output:
        cfg.output_video = output
    if frame_limit is not None:
        cfg.video.frame_limit = frame_limit
    if enhancer:
        cfg.face_enhancement.model = enhancer
    if no_enhance:
        cfg.face_enhancement.enabled = False
    if no_temporal:
        cfg.temporal.enabled = False
    if gpu is not None:
        cfg.hardware.gpu_id = gpu

    # Validate inputs
    if cfg.mode == "photo" and not cfg.source_image:
        console.print("[red]Error: --source is required for photo mode[/red]")
        raise click.Abort()
    if cfg.mode == "anime" and not cfg.anime_image:
        console.print("[red]Error: --anime-source is required for anime mode[/red]")
        raise click.Abort()
    if not os.path.exists(video):
        console.print(f"[red]Error: video not found: {video}[/red]")
        raise click.Abort()

    # Run pipeline
    if cfg.mode == "photo":
        from src.pipeline.photo_pipeline import PhotoPipeline
        pipeline = PhotoPipeline(cfg)
        result = pipeline.run(
            source_image_path=cfg.source_image,
            input_video_path=video,
            output_video_path=cfg.output_video,
        )
    elif cfg.mode == "anime":
        from src.pipeline.anime_pipeline import AnimePipeline
        pipeline = AnimePipeline(cfg)
        result = pipeline.run(
            anime_image_path=cfg.anime_image,
            input_video_path=video,
            output_video_path=cfg.output_video,
        )
    else:
        console.print(f"[red]Unknown mode: {cfg.mode}[/red]")
        raise click.Abort()

    console.print(f"\n[bold green]Output saved to: {result}[/bold green]")


@cli.command()
def info():
    """Show GPU and environment information."""
    from src.utils.gpu_utils import print_gpu_info, get_vram_info
    import sys
    import platform

    console.print(f"[bold]System Info[/bold]")
    console.print(f"  Platform: {platform.system()} {platform.release()}")
    console.print(f"  Python:   {sys.version.split()[0]}")

    try:
        import torch
        console.print(f"  PyTorch:  {torch.__version__}")
        console.print(f"  CUDA:     {torch.version.cuda}")
    except ImportError:
        console.print("  PyTorch:  [red]not installed[/red]")

    try:
        import onnxruntime as ort
        console.print(f"  ONNXRuntime: {ort.__version__}")
        console.print(f"  Providers: {ort.get_available_providers()}")
    except ImportError:
        console.print("  ONNXRuntime: [red]not installed[/red]")

    console.print("\n[bold]GPU Info[/bold]")
    print_gpu_info()


@cli.command()
@click.option("--model", "-m", multiple=True,
              type=click.Choice(["inswapper_128", "codeformer", "gfpgan", "all"]),
              default=["all"], show_default=True,
              help="Model(s) to download")
@click.option("--models-dir", default="models", show_default=True, help="Models directory")
def download(model, models_dir):
    """Download required model weights."""
    import subprocess
    script = os.path.join(os.path.dirname(os.path.dirname(__file__)), "scripts", "download_models.py")
    models_arg = list(model) if model else ["all"]
    for m in models_arg:
        subprocess.run([sys.executable, script, "--model", m, "--models-dir", models_dir])


if __name__ == "__main__":
    cli()
