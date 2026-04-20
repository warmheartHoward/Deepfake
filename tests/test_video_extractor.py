"""Tests for video extraction. Requires ffmpeg in PATH."""
import os
import subprocess
import tempfile
import pytest
from pathlib import Path

from src.video.extractor import get_video_info, extract_frames, extract_audio


def _has_ffmpeg():
    result = subprocess.run(["ffmpeg", "-version"], capture_output=True)
    return result.returncode == 0


def _create_test_video(path: str, duration: float = 2.0, fps: int = 25) -> None:
    """Create a short synthetic test video using ffmpeg."""
    subprocess.run([
        "ffmpeg", "-y",
        "-f", "lavfi",
        "-i", f"testsrc=duration={duration}:size=320x240:rate={fps}",
        "-f", "lavfi",
        "-i", f"sine=frequency=440:duration={duration}",
        "-c:v", "libx264",
        "-c:a", "aac",
        "-shortest",
        str(path),
    ], capture_output=True, check=True)


@pytest.mark.skipif(not _has_ffmpeg(), reason="ffmpeg not installed")
class TestVideoExtractor:

    def test_get_video_info(self, tmp_path):
        video_path = str(tmp_path / "test.mp4")
        _create_test_video(video_path, duration=2.0, fps=25)

        info = get_video_info(video_path)

        assert info["fps"] == pytest.approx(25.0, abs=0.5)
        assert info["width"] == 320
        assert info["height"] == 240
        assert info["duration"] == pytest.approx(2.0, abs=0.5)
        assert info["has_audio"] is True
        assert info["nb_frames"] > 0

    def test_extract_frames(self, tmp_path):
        video_path = str(tmp_path / "test.mp4")
        frames_dir = str(tmp_path / "frames")
        _create_test_video(video_path, duration=2.0, fps=25)

        n = extract_frames(video_path, frames_dir)

        assert n >= 40  # 2s * 25fps = 50 frames (approx)
        frames = sorted(Path(frames_dir).glob("*.png"))
        assert len(frames) == n
        # Check naming: 000001.png, 000002.png, ...
        assert frames[0].name == "000001.png"

    def test_extract_frames_with_limit(self, tmp_path):
        video_path = str(tmp_path / "test.mp4")
        frames_dir = str(tmp_path / "frames_limited")
        _create_test_video(video_path, duration=5.0, fps=25)

        n = extract_frames(video_path, frames_dir, frame_limit=10)
        assert n == 10

    def test_extract_audio(self, tmp_path):
        video_path = str(tmp_path / "test.mp4")
        audio_path = str(tmp_path / "audio.aac")
        _create_test_video(video_path, duration=2.0, fps=25)

        has_audio = extract_audio(video_path, audio_path)
        assert has_audio is True
        assert os.path.getsize(audio_path) > 0

    def test_extract_audio_no_audio_track(self, tmp_path):
        # Create video without audio
        video_path = str(tmp_path / "no_audio.mp4")
        subprocess.run([
            "ffmpeg", "-y",
            "-f", "lavfi", "-i", "testsrc=duration=1:size=320x240:rate=25",
            "-an", str(video_path),
        ], capture_output=True, check=True)
        audio_path = str(tmp_path / "audio.aac")

        has_audio = extract_audio(video_path, audio_path)
        assert has_audio is False
