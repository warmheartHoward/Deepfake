"""Benchmark GPU throughput for face swap pipeline.

Run: python scripts/benchmark_gpu.py --video input.mp4 --source ref.jpg --frames 100
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import argparse
import time
from pathlib import Path
import cv2
from rich.console import Console
from rich.table import Table

console = Console()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", "-v", required=True, help="Test video path")
    parser.add_argument("--source", "-s", required=True, help="Source face image")
    parser.add_argument("--frames", type=int, default=100, help="Number of frames to benchmark")
    parser.add_argument("--gpu", type=int, default=0, help="GPU device ID")
    parser.add_argument("--models-dir", default="models")
    parser.add_argument("--enhance", action="store_true", help="Include enhancement in benchmark")
    args = parser.parse_args()

    console.rule("[bold cyan]DeepFace - GPU Benchmark[/bold cyan]")

    from src.face.detector import FaceDetector
    from src.face.aligner import FaceAligner
    from src.face.selector import FaceSelector
    from src.swap.inswapper import InSwapper
    from src.core.config import FaceSelectorConfig
    from src.utils.gpu_utils import get_onnx_providers, get_vram_info

    models_dir = Path(args.models_dir)
    vram = get_vram_info(args.gpu)
    console.print(f"GPU {args.gpu}: {vram['total']}MB total, {vram['free']}MB free")

    # Load models (time this separately)
    t0 = time.time()
    detector = FaceDetector(models_dir=models_dir, gpu_id=args.gpu)
    aligner = FaceAligner(face_size=128)
    selector = FaceSelector(FaceSelectorConfig())
    providers = get_onnx_providers(["CUDAExecutionProvider", "CPUExecutionProvider"], args.gpu)
    swapper = InSwapper(models_dir / "inswapper" / "inswapper_128.onnx", providers)
    load_time = time.time() - t0
    console.print(f"Model load time: {load_time:.2f}s")

    # Source embedding
    src_img = cv2.imread(args.source)
    src_faces = detector.detect(src_img)
    if not src_faces:
        console.print("[red]No face in source image[/red]")
        return 1
    src_emb = max(src_faces, key=lambda f: f.det_score).embedding.flatten()

    # Extract test frames
    import tempfile, shutil
    temp_dir = tempfile.mkdtemp()
    try:
        cap = cv2.VideoCapture(args.video)
        fps_src = cap.get(cv2.CAP_PROP_FPS)
        frames = []
        count = 0
        while count < args.frames:
            ret, frame = cap.read()
            if not ret:
                break
            frames.append(frame)
            count += 1
        cap.release()
        console.print(f"Loaded {len(frames)} frames from {args.video} (source fps: {fps_src:.1f})")

        if not frames:
            console.print("[red]No frames extracted[/red]")
            return 1

        # Benchmark detection
        console.print("\n[bold]Benchmarking detection...[/bold]")
        t0 = time.time()
        all_faces = []
        for frame in frames:
            faces = detector.detect(frame)
            all_faces.append(faces)
        detect_time = time.time() - t0
        detect_fps = len(frames) / detect_time

        # Benchmark swap (only on frames with detected faces)
        valid = [(f, fa[0]) for f, fa in zip(frames, all_faces) if fa]
        console.print(f"\n[bold]Benchmarking swap ({len(valid)} frames with faces)...[/bold]")
        t0 = time.time()
        for frame, face in valid:
            swapper.swap(src_emb, face, frame, aligner)
        swap_time = time.time() - t0
        swap_fps = len(valid) / swap_time if valid else 0

        # Results table
        table = Table(title="Benchmark Results", show_header=True, header_style="bold magenta")
        table.add_column("Stage", style="cyan")
        table.add_column("Frames", style="white")
        table.add_column("Time (s)", style="white")
        table.add_column("FPS", style="bold green")

        table.add_row("Detection (buffalo_l)", str(len(frames)), f"{detect_time:.2f}", f"{detect_fps:.1f}")
        table.add_row("Face Swap (InSwapper)", str(len(valid)), f"{swap_time:.2f}", f"{swap_fps:.1f}")

        if args.enhance:
            from src.enhance.gfpgan_enhancer import GFPGANEnhancer
            enh = GFPGANEnhancer(models_dir / "gfpgan" / "GFPGANv1.4.pth", device=f"cuda:{args.gpu}")
            swapped_frames = [swapper.swap(src_emb, fa, fr, aligner) for fr, fa in valid[:20]]
            t0 = time.time()
            for sf in swapped_frames:
                enh.enhance_frame_faces(sf)
            enh_time = time.time() - t0
            enh_fps = len(swapped_frames) / enh_time
            table.add_row("Enhancement (GFPGAN)", str(len(swapped_frames)), f"{enh_time:.2f}", f"{enh_fps:.1f}")

        console.print(table)

        # Estimate total pipeline throughput
        bottleneck_fps = min(detect_fps, swap_fps)
        console.print(f"\n[bold]Pipeline bottleneck: {bottleneck_fps:.1f} FPS[/bold]")
        console.print(f"[dim]Source video: {fps_src:.1f} FPS[/dim]")
        if bottleneck_fps >= fps_src:
            console.print("[green]✓ Pipeline can process this video faster than real-time[/green]")
        else:
            factor = fps_src / bottleneck_fps
            console.print(f"[yellow]Pipeline is {factor:.1f}x slower than real-time[/yellow]")

    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)

    return 0


if __name__ == "__main__":
    sys.exit(main())
