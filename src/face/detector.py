from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

from rich.console import Console

console = Console()


class FaceDetector:
    """Wraps InsightFace FaceAnalysis with buffalo_l for detection + ArcFace embedding."""

    def __init__(
        self,
        models_dir: str | Path,
        det_size: Tuple[int, int] = (640, 640),
        det_thresh: float = 0.5,
        gpu_id: int = 0,
    ):
        self.models_dir = Path(models_dir)
        self.det_size = det_size
        self.det_thresh = det_thresh
        self.gpu_id = gpu_id
        self._app = None

    def _load(self) -> None:
        if self._app is not None:
            return
        try:
            from insightface.app import FaceAnalysis
        except ImportError:
            raise ImportError(
                "insightface not installed. Run:\n"
                "  conda install cmake -c conda-forge -y\n"
                "  pip install insightface==0.7.3"
            )

        # root= redirects model download away from ~/.insightface/
        self._app = FaceAnalysis(
            name="buffalo_l",
            root=str(self.models_dir),
            providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
        )
        self._app.prepare(ctx_id=self.gpu_id, det_size=self.det_size, det_thresh=self.det_thresh)
        console.print("[green]✓ FaceAnalysis (buffalo_l) loaded[/green]")

    def detect(self, image_bgr: np.ndarray) -> List:
        """Detect faces in a BGR image. Returns list of InsightFace Face objects."""
        self._load()
        faces = self._app.get(image_bgr)
        return faces

    def detect_single(self, image_bgr: np.ndarray) -> Optional[object]:
        """Detect the highest-confidence face. Returns None if no face found."""
        faces = self.detect(image_bgr)
        if not faces:
            return None
        return max(faces, key=lambda f: f.det_score)

    @property
    def app(self):
        self._load()
        return self._app
