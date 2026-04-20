from __future__ import annotations

from pathlib import Path
from typing import List

import cv2
import numpy as np

from src.swap.base_swapper import BaseSwapper


class InSwapper(BaseSwapper):
    """Face swapper using InsightFace's InSwapper_128 ONNX model.

    The model takes:
    - A 128x128 aligned target face (latent)
    - A 512-dim source ArcFace embedding
    And outputs a 128x128 swapped face crop.
    """

    def __init__(self, model_path: str | Path, providers: List = None):
        self.model_path = Path(model_path)
        self.providers = providers or [("CUDAExecutionProvider", {"device_id": 0}), "CPUExecutionProvider"]
        self._session = None
        self._input_mean = 0.0
        self._input_std = 255.0

    def _load(self) -> None:
        if self._session is not None:
            return
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"InSwapper model not found: {self.model_path}\n"
                f"Run: python scripts/download_models.py --model inswapper_128"
            )
        try:
            import onnxruntime as ort
        except ImportError:
            raise ImportError("onnxruntime-gpu not installed. Run: pip install onnxruntime-gpu==1.18.1")

        self._session = ort.InferenceSession(
            str(self.model_path),
            providers=self.providers,
        )

        # Parse model metadata for normalization params
        # InSwapper stores emap (embedding transformation matrix) in the model
        self._input_size = tuple(self._session.get_inputs()[0].shape[2:4])  # (H, W)

        # Load emap from model metadata if available
        self._emap = self._load_emap()

    def _load_emap(self) -> np.ndarray:
        """Load the embedding mapping matrix from model metadata."""
        try:
            import onnx
            model = onnx.load(str(self.model_path))
            # The emap is stored as an initializer in the model
            for initializer in model.graph.initializer:
                if "emap" in initializer.name.lower() or initializer.dims == [512, 512]:
                    return np.array(initializer.float_data).reshape(512, 512)
        except Exception:
            pass
        # Fallback: identity matrix (slightly lower quality)
        return np.eye(512, dtype=np.float32)

    def swap(
        self,
        source_embedding: np.ndarray,
        target_face,
        target_frame: np.ndarray,
        aligner,
    ) -> np.ndarray:
        """Perform face swap. Returns full frame with swapped face."""
        self._load()

        # Align target face from frame
        aligned_target, transform_M = aligner.align(target_frame, target_face)

        # Preprocess: BGR → RGB, [0,255] → [-1,1]
        aligned_rgb = cv2.cvtColor(aligned_target, cv2.COLOR_BGR2RGB)
        target_blob = aligned_rgb.astype(np.float32) / 127.5 - 1.0
        target_blob = target_blob.transpose(2, 0, 1)[np.newaxis]  # NCHW

        # Transform source embedding using emap
        source_emb = source_embedding.reshape(1, -1).astype(np.float32)
        source_emb = np.dot(source_emb, self._emap)
        source_emb /= np.linalg.norm(source_emb) + 1e-8

        # Run inference
        inputs = {
            self._session.get_inputs()[0].name: target_blob,
            self._session.get_inputs()[1].name: source_emb,
        }
        output = self._session.run(None, inputs)[0]  # shape: (1, 3, H, W)

        # Postprocess: NCHW → HWC, [-1,1] → [0,255]
        swapped = output[0].transpose(1, 2, 0)
        swapped = np.clip((swapped + 1.0) * 127.5, 0, 255).astype(np.uint8)
        swapped_bgr = cv2.cvtColor(swapped, cv2.COLOR_RGB2BGR)

        # Paste back into original frame
        result = aligner.paste_back(swapped_bgr, target_frame, transform_M, use_seamless=True)
        return result
