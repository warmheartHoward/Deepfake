from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from rich.console import Console

console = Console()


class GFPGANEnhancer:
    """Face enhancement using GFPGAN v1.4 (faster alternative to CodeFormer).

    Requires: pip install gfpgan==1.3.8
    """

    def __init__(
        self,
        model_path: str | Path,
        device: str = "cuda:0",
        upscale: int = 1,
    ):
        self.model_path = Path(model_path)
        self.device = device
        self.upscale = upscale
        self._restorer = None

    def _load(self) -> None:
        if self._restorer is not None:
            return

        if not self.model_path.exists():
            raise FileNotFoundError(
                f"GFPGAN model not found: {self.model_path}\n"
                f"Run: python scripts/download_models.py --model gfpgan"
            )

        try:
            from gfpgan import GFPGANer
        except ImportError:
            raise ImportError("gfpgan not installed. Run: pip install gfpgan==1.3.8")

        import torch
        device_str = self.device if torch.cuda.is_available() else "cpu"

        self._restorer = GFPGANer(
            model_path=str(self.model_path),
            upscale=self.upscale,
            arch="clean",
            channel_multiplier=2,
            bg_upsampler=None,
            device=torch.device(device_str),
        )
        console.print("[green]✓ GFPGAN loaded[/green]")

    def enhance_frame_faces(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Detect and enhance all faces in a frame. Returns enhanced frame."""
        self._load()

        _, _, output = self._restorer.enhance(
            frame_bgr,
            has_aligned=False,
            only_center_face=False,
            paste_back=True,
        )

        return output if output is not None else frame_bgr
