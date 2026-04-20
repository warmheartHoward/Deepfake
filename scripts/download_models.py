"""Model download script for DeepFace.

Usage:
    python scripts/download_models.py --model all
    python scripts/download_models.py --model inswapper_128
    python scripts/download_models.py --model codeformer
    python scripts/download_models.py --model gfpgan
    python scripts/download_models.py --model sdxl_base   # Mode B, 5070Ti/4090 only
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from rich.console import Console
from rich.progress import BarColumn, DownloadColumn, Progress, TextColumn, TransferSpeedColumn

console = Console()

PROJECT_ROOT = Path(__file__).parent.parent
MODELS_DIR = PROJECT_ROOT / "models"

# Model registry
MODELS = {
    "inswapper_128": {
        "desc": "InSwapper 128x128 face swap model (ONNX, 555MB)",
        "local_path": "inswapper/inswapper_128.onnx",
        "type": "url",
        # Primary: direct download from known mirror
        "url": "https://huggingface.co/thebiglaskowski/inswapper_128.onnx/resolve/main/inswapper_128.onnx",
        "size_mb": 555,
    },
    "codeformer": {
        "desc": "CodeFormer face restoration model (376MB)",
        "local_path": "codeformer/codeformer.pth",
        "type": "url",
        "url": "https://github.com/sczhou/CodeFormer/releases/download/v0.1.0/codeformer.pth",
        "size_mb": 376,
    },
    "gfpgan": {
        "desc": "GFPGAN v1.4 face enhancement model (332MB)",
        "local_path": "gfpgan/GFPGANv1.4.pth",
        "type": "url",
        "url": "https://github.com/TencentARC/GFPGAN/releases/download/v1.3.0/GFPGANv1.4.pth",
        "size_mb": 332,
    },
    "detection_model": {
        "desc": "RetinaFace detection model for CodeFormer (104MB)",
        "local_path": "codeformer/detection_Resnet50_Final.pth",
        "type": "url",
        "url": "https://github.com/sczhou/CodeFormer/releases/download/v0.1.0/detection_Resnet50_Final.pth",
        "size_mb": 104,
    },
    "parsing_model": {
        "desc": "Face parsing model for CodeFormer (85MB)",
        "local_path": "codeformer/parsing_parsenet.pth",
        "type": "url",
        "url": "https://github.com/sczhou/CodeFormer/releases/download/v0.1.0/parsing_parsenet.pth",
        "size_mb": 85,
    },
    # Mode B models (require 5070Ti / 4090 with 16GB+ VRAM)
    "sdxl_base": {
        "desc": "Stable Diffusion XL base model fp16 (~6.5GB) - REQUIRES 16GB+ VRAM",
        "local_path": "sdxl/stable-diffusion-xl-base-1.0",
        "type": "hf_snapshot",
        "repo_id": "stabilityai/stable-diffusion-xl-base-1.0",
        "size_mb": 6500,
    },
    "ip_adapter_faceid_plusv2": {
        "desc": "IP-Adapter FaceID PlusV2 for SDXL (~920MB) - Mode B",
        "local_path": "ip_adapter/ip-adapter-faceid-plusv2_sdxl.bin",
        "type": "hf_file",
        "repo_id": "h94/IP-Adapter-FaceID",
        "filename": "sdxl_models/ip-adapter-faceid-plusv2_sdxl.bin",
        "size_mb": 920,
    },
    "ip_adapter_lora": {
        "desc": "IP-Adapter FaceID PlusV2 LoRA for SDXL (~800MB) - Mode B",
        "local_path": "ip_adapter/ip-adapter-faceid-plusv2_sdxl_lora.safetensors",
        "type": "hf_file",
        "repo_id": "h94/IP-Adapter-FaceID",
        "filename": "sdxl_models/ip-adapter-faceid-plusv2_sdxl_lora.safetensors",
        "size_mb": 800,
    },
    "image_encoder": {
        "desc": "CLIP image encoder for IP-Adapter (~2.5GB) - Mode B",
        "local_path": "ip_adapter/image_encoder",
        "type": "hf_snapshot",
        "repo_id": "h94/IP-Adapter-FaceID",
        "allow_patterns": ["image_encoder/*"],
        "size_mb": 2500,
    },
}

MODE_A_MODELS = ["inswapper_128", "codeformer", "gfpgan", "detection_model", "parsing_model"]
MODE_B_MODELS = ["sdxl_base", "ip_adapter_faceid_plusv2", "ip_adapter_lora", "image_encoder"]


def download_url(url: str, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    with Progress(
        TextColumn("[bold blue]{task.fields[filename]}"),
        BarColumn(),
        DownloadColumn(),
        TransferSpeedColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("download", filename=target.name, total=None)

        def reporthook(block_num, block_size, total_size):
            if total_size > 0:
                progress.update(task, total=total_size, completed=min(block_num * block_size, total_size))

        urllib.request.urlretrieve(url, str(target), reporthook=reporthook)


def download_hf_file(repo_id: str, filename: str, target: Path) -> None:
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        raise ImportError("Run: pip install huggingface_hub")

    target.parent.mkdir(parents=True, exist_ok=True)
    console.print(f"  Downloading {filename} from {repo_id}...")
    cached = hf_hub_download(repo_id=repo_id, filename=filename)
    import shutil
    shutil.copy2(cached, target)


def download_hf_snapshot(repo_id: str, target_dir: Path, allow_patterns=None) -> None:
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        raise ImportError("Run: pip install huggingface_hub")

    target_dir.mkdir(parents=True, exist_ok=True)
    console.print(f"  Downloading snapshot from {repo_id}...")
    kwargs = {"repo_id": repo_id, "local_dir": str(target_dir)}
    if allow_patterns:
        kwargs["allow_patterns"] = allow_patterns
    snapshot_download(**kwargs)


def download_model(name: str, models_dir: Path) -> None:
    if name not in MODELS:
        console.print(f"[red]Unknown model: {name}[/red]")
        console.print(f"Available: {', '.join(MODELS.keys())}")
        return

    m = MODELS[name]
    target = models_dir / m["local_path"]

    # Check if already exists
    if target.exists() and (target.is_file() and target.stat().st_size > 0 or target.is_dir()):
        console.print(f"[green]✓ {name} already exists: {target}[/green]")
        return

    console.print(f"\n[bold cyan]Downloading {name}[/bold cyan]")
    console.print(f"  {m['desc']}")

    if m["type"] == "url":
        download_url(m["url"], target)
    elif m["type"] == "hf_file":
        download_hf_file(m["repo_id"], m["filename"], target)
    elif m["type"] == "hf_snapshot":
        download_hf_snapshot(
            m["repo_id"],
            target,
            m.get("allow_patterns"),
        )

    console.print(f"[green]✓ {name} downloaded successfully[/green]")


def main():
    parser = argparse.ArgumentParser(description="Download DeepFace model weights")
    parser.add_argument(
        "--model", "-m",
        choices=list(MODELS.keys()) + ["all", "mode_a", "mode_b"],
        default="all",
        help="Model to download. 'all'=both modes, 'mode_a'=photo swap only, 'mode_b'=anime only",
    )
    parser.add_argument(
        "--models-dir",
        default=str(MODELS_DIR),
        help=f"Models directory (default: {MODELS_DIR})",
    )
    args = parser.parse_args()

    models_dir = Path(args.models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)

    if args.model == "all":
        targets = MODE_A_MODELS + MODE_B_MODELS
    elif args.model == "mode_a":
        targets = MODE_A_MODELS
    elif args.model == "mode_b":
        targets = MODE_B_MODELS
    else:
        targets = [args.model]

    console.rule("[bold cyan]DeepFace Model Downloader[/bold cyan]")
    console.print(f"Models directory: {models_dir}")
    console.print(f"Downloading: {', '.join(targets)}\n")

    for name in targets:
        try:
            download_model(name, models_dir)
        except Exception as e:
            console.print(f"[red]Failed to download {name}: {e}[/red]")
            continue

    console.rule("[bold green]Download complete[/bold green]")


if __name__ == "__main__":
    main()
