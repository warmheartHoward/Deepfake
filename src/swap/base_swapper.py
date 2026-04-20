from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class BaseSwapper(ABC):
    """Abstract base class for face swap implementations.

    Subclasses implement swap() using different backends (ONNX, PyTorch, etc.).
    """

    @abstractmethod
    def swap(
        self,
        source_embedding: np.ndarray,
        target_face,
        target_frame: np.ndarray,
        aligner,
    ) -> np.ndarray:
        """Swap source identity onto target face in target_frame.

        Args:
            source_embedding: 512-dim ArcFace embedding from source reference image.
            target_face: InsightFace Face object detected in target_frame.
            target_frame: Full BGR frame in which the face will be swapped.
            aligner: FaceAligner instance for crop/paste operations.

        Returns:
            Full frame (BGR uint8) with swapped face blended in.
        """
        ...
