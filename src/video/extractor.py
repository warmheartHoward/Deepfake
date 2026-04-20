from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Optional

from rich.console import Console
from rich.progress import track

console = Console()


def get_video_info(video_path: str) -> dict:
    """Return metadata dict: fps, width, height, duration, nb_frames, has_audio, codec."""
    cmd = [
        "ffprobe", "-v", "quiet",
        "-print_format", "json",
        "-show_streams",
        "-show_format",
        str(video_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffprobe failed: {result.stderr}")

    data = json.loads(result.stdout)
    info = {
        "fps": 30.0,
        "width": 0,
        "height": 0,
        "duration": 0.0,
        "nb_frames": 0,
        "has_audio": False,
        "video_codec": "unknown",
    }

    for stream in data.get("streams", []):
        if stream.get("codec_type") == "video":
            # Parse fps from r_frame_rate (e.g. "30/1" or "30000/1001")
            r_fr = stream.get("r_frame_rate", "30/1")
            num, den = r_fr.split("/")
            info["fps"] = float(num) / float(den) if float(den) != 0 else 30.0
            info["width"] = int(stream.get("width", 0))
            info["height"] = int(stream.get("height", 0))
            info["video_codec"] = stream.get("codec_name", "unknown")

            # nb_frames may be a string or absent
            nb = stream.get("nb_frames")
            if nb and nb != "N/A":
                info["nb_frames"] = int(nb)

        elif stream.get("codec_type") == "audio":
            info["has_audio"] = True

    fmt = data.get("format", {})
    info["duration"] = float(fmt.get("duration", 0.0))

    # Estimate nb_frames if not available
    if info["nb_frames"] == 0 and info["duration"] > 0:
        info["nb_frames"] = int(info["duration"] * info["fps"])

    return info


def extract_frames(
    video_path: str,
    output_dir: str,
    fps: Optional[float] = None,
    frame_limit: Optional[int] = None,
    quality: int = 2,
) -> int:
    """Extract video frames to output_dir as %06d.png.

    Args:
        video_path: Input video file path.
        output_dir: Directory to write PNG frames.
        fps: Target FPS. None = use source FPS.
        frame_limit: Max frames to extract (for debug/testing).
        quality: PNG compression quality for ffmpeg (2=high quality, lower=faster).

    Returns:
        Number of frames extracted.
    """
    os.makedirs(output_dir, exist_ok=True)

    cmd = ["ffmpeg", "-y", "-i", str(video_path)]

    if fps is not None:
        cmd += ["-vf", f"fps={fps}"]

    if frame_limit is not None:
        cmd += ["-vframes", str(frame_limit)]

    cmd += [
        "-compression_level", str(quality),
        "-pix_fmt", "bgr24",
        os.path.join(output_dir, "%06d.png"),
    ]

    console.print(f"[cyan]Extracting frames from {Path(video_path).name}...[/cyan]")
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg frame extraction failed:\n{result.stderr}")

    frames = sorted(Path(output_dir).glob("*.png"))
    n = len(frames)
    console.print(f"[green]✓ Extracted {n} frames to {output_dir}[/green]")
    return n


def extract_audio(video_path: str, output_path: str) -> bool:
    """Extract audio track from video as AAC. Returns True if audio found."""
    cmd = [
        "ffmpeg", "-y",
        "-i", str(video_path),
        "-vn",
        "-acodec", "copy",
        str(output_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        # Video may have no audio - not an error
        return False
    return os.path.exists(output_path) and os.path.getsize(output_path) > 0
