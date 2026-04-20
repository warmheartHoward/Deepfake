from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Optional

from rich.console import Console

console = Console()


def assemble_video(
    frames_dir: str,
    output_path: str,
    fps: float,
    audio_path: Optional[str] = None,
    codec: str = "libx264",
    crf: int = 18,
    preset: str = "slow",
    pix_fmt: str = "yuv420p",
) -> None:
    """Assemble PNG frames + optional audio into output video.

    Args:
        frames_dir: Directory containing %06d.png frames (sorted).
        output_path: Output video file path.
        fps: Frame rate for output video.
        audio_path: Optional audio file (AAC) to mux in.
        codec: Video codec (libx264 | h264_nvenc | libx265).
        crf: Constant rate factor (lower = better quality, larger file).
        preset: Encoder preset (slow/medium/fast for libx264; p1-p7 for nvenc).
        pix_fmt: Pixel format (yuv420p for maximum compatibility).
    """
    os.makedirs(Path(output_path).parent, exist_ok=True)

    frame_pattern = os.path.join(frames_dir, "%06d.png")

    # Check frames exist
    frames = sorted(Path(frames_dir).glob("*.png"))
    if not frames:
        raise RuntimeError(f"No PNG frames found in {frames_dir}")

    console.print(f"[cyan]Assembling {len(frames)} frames → {Path(output_path).name}[/cyan]")

    # Build ffmpeg command
    cmd = [
        "ffmpeg", "-y",
        "-framerate", str(fps),
        "-i", frame_pattern,
    ]

    if audio_path and os.path.exists(audio_path):
        cmd += ["-i", str(audio_path)]
        cmd += ["-c:a", "aac", "-b:a", "192k"]
        cmd += ["-map", "0:v", "-map", "1:a"]
        cmd += ["-shortest"]
    else:
        cmd += ["-an"]  # no audio

    # Video codec settings
    if codec == "h264_nvenc":
        cmd += [
            "-c:v", "h264_nvenc",
            "-preset", preset,
            "-cq", str(crf),
            "-pix_fmt", pix_fmt,
        ]
    elif codec == "libx265":
        cmd += [
            "-c:v", "libx265",
            "-crf", str(crf),
            "-preset", preset,
            "-pix_fmt", pix_fmt,
        ]
    else:  # libx264 (default)
        cmd += [
            "-c:v", "libx264",
            "-crf", str(crf),
            "-preset", preset,
            "-pix_fmt", pix_fmt,
        ]

    cmd.append(str(output_path))

    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg assembly failed:\n{result.stderr}")

    size_mb = os.path.getsize(output_path) / (1024 ** 2)
    console.print(f"[green]✓ Output video: {output_path} ({size_mb:.1f} MB)[/green]")
