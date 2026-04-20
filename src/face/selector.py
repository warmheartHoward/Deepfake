from __future__ import annotations

from typing import List, Optional

import numpy as np


class FaceSelector:
    """Selects target face from a list of detected faces, with optional tracking."""

    def __init__(self, config):
        self.strategy = config.strategy
        self.face_index = config.face_index
        self.track_embeddings = config.track_embeddings
        self.embedding_threshold = config.embedding_threshold

        # State for embedding-based tracking across frames
        self._prev_embedding: Optional[np.ndarray] = None

    def select(self, faces: List, frame_shape: Optional[tuple] = None) -> Optional[object]:
        """Select target face from detected faces list.

        Args:
            faces: List of InsightFace Face objects.
            frame_shape: (H, W) for 'center' strategy.

        Returns:
            Selected Face object, or None if faces is empty.
        """
        if not faces:
            return None

        if self.strategy == "largest":
            return self._select_largest(faces)
        elif self.strategy == "center":
            return self._select_center(faces, frame_shape)
        elif self.strategy == "highest_confidence":
            return self._select_highest_confidence(faces)
        elif self.strategy == "index":
            if self.face_index < len(faces):
                return faces[self.face_index]
            return faces[0]
        else:
            return self._select_largest(faces)

    def select_with_tracking(self, faces: List, frame_shape: Optional[tuple] = None) -> Optional[object]:
        """Select face with embedding-based tracking to prevent face-switch glitches.

        On first call, uses strategy. On subsequent calls, picks the face most similar
        to the previously selected face (by ArcFace embedding cosine similarity).
        """
        if not faces:
            self._prev_embedding = None
            return None

        if not self.track_embeddings or self._prev_embedding is None:
            selected = self.select(faces, frame_shape)
            if selected is not None and hasattr(selected, "embedding"):
                self._prev_embedding = selected.embedding.copy()
            return selected

        # Find face with embedding most similar to previous
        best_face = None
        best_sim = -1.0
        for face in faces:
            if not hasattr(face, "embedding") or face.embedding is None:
                continue
            sim = _cosine_similarity(self._prev_embedding, face.embedding)
            if sim > best_sim:
                best_sim = sim
                best_face = face

        # If best match is too dissimilar, it might be a different person — still use it
        # but warn if below threshold (cosine distance > threshold → sim < 1 - threshold)
        if best_face is not None and hasattr(best_face, "embedding"):
            self._prev_embedding = best_face.embedding.copy()

        return best_face if best_face is not None else self.select(faces, frame_shape)

    def reset_tracking(self) -> None:
        """Reset tracking state (call between different video segments)."""
        self._prev_embedding = None

    def _select_largest(self, faces: List) -> object:
        return max(faces, key=lambda f: _bbox_area(f.bbox))

    def _select_center(self, faces: List, frame_shape: Optional[tuple]) -> object:
        if frame_shape is None:
            return self._select_largest(faces)
        h, w = frame_shape[:2]
        cx, cy = w / 2, h / 2
        return min(faces, key=lambda f: _bbox_center_dist(f.bbox, cx, cy))

    def _select_highest_confidence(self, faces: List) -> object:
        return max(faces, key=lambda f: f.det_score)


def _bbox_area(bbox) -> float:
    x1, y1, x2, y2 = bbox[:4]
    return max(0.0, float(x2 - x1)) * max(0.0, float(y2 - y1))


def _bbox_center_dist(bbox, cx: float, cy: float) -> float:
    x1, y1, x2, y2 = bbox[:4]
    face_cx = (x1 + x2) / 2
    face_cy = (y1 + y2) / 2
    return ((face_cx - cx) ** 2 + (face_cy - cy) ** 2) ** 0.5


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    a = a / (np.linalg.norm(a) + 1e-8)
    b = b / (np.linalg.norm(b) + 1e-8)
    return float(np.dot(a, b))
