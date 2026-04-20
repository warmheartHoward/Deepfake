from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from rich.console import Console

from src.core.config import Config
from src.pipeline.photo_pipeline import PhotoPipeline

console = Console()


class AnimePipeline:
    """Mode B pipeline: anime character → humanize → video face swap.

    Steps:
    1. Run AnimeHumanizer: anime image → realistic face image (temp file)
    2. Run PhotoPipeline with the humanized face as source
    """

    def __init__(self, config: Config):
        self.config = config
        self._humanizer = None
        self._photo_pipeline = None

    def _get_humanizer(self):
        if self._humanizer is None:
            from src.anime.humanizer import AnimeHumanizer
            self._humanizer = AnimeHumanizer(
                models_dir=self.config.get_models_dir(),
                device=f"cuda:{self.config.hardware.gpu_id}",
                num_inference_steps=self.config.anime.num_inference_steps,
                guidance_scale=self.config.anime.guidance_scale,
                ip_adapter_scale=self.config.anime.ip_adapter_scale,
                use_controlnet=self.config.anime.use_controlnet,
                output_resolution=self.config.anime.output_resolution,
                cpu_offload=self.config.anime.cpu_offload,
                seed=self.config.anime.seed,
            )
        return self._humanizer

    def run(
        self,
        anime_image_path: str,
        input_video_path: str,
        output_video_path: Optional[str] = None,
        save_humanized: bool = True,
    ) -> str:
        """Run the full anime pipeline.

        Args:
            anime_image_path: Path to anime character image.
            input_video_path: Input video to swap faces in.
            output_video_path: Output path (auto-generated if None).
            save_humanized: Save the intermediate humanized face image.

        Returns:
            Path to output video.
        """
        console.rule("[bold cyan]DeepFace - Anime Pipeline[/bold cyan]")
        console.print(f"Anime source: {anime_image_path}")
        console.print(f"Video:        {input_video_path}")

        # ── Step 1: Humanize anime character ─────────────────────────
        console.print("\n[bold]Step 1/2: Humanizing anime character...[/bold]")

        humanized_dir = self.config.get_output_dir() / "humanized"
        humanized_dir.mkdir(parents=True, exist_ok=True)

        stem = Path(anime_image_path).stem
        humanized_path = str(humanized_dir / f"{stem}_humanized.png")

        humanizer = self._get_humanizer()
        humanizer.humanize(
            anime_image_path=anime_image_path,
            output_path=humanized_path if save_humanized else None,
        )

        if save_humanized:
            console.print(f"  [dim]Humanized face saved: {humanized_path}[/dim]")

        # ── Step 2: Run photo pipeline with humanized face ────────────
        console.print("\n[bold]Step 2/2: Running face swap pipeline...[/bold]")

        if output_video_path is None:
            out_dir = self.config.get_output_dir()
            vid_stem = Path(input_video_path).stem
            output_video_path = str(out_dir / f"{vid_stem}_anime_swapped.mp4")

        photo_pipeline = PhotoPipeline(self.config)
        result = photo_pipeline.run(
            source_image_path=humanized_path,
            input_video_path=input_video_path,
            output_video_path=output_video_path,
        )

        return result
