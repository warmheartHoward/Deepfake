from __future__ import annotations

import cv2
import numpy as np
from typing import Tuple, Optional


def bgr_to_rgb(image: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def rgb_to_bgr(image: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(image, cv2.COLOR_RGB2BGR)


def resize_with_aspect(image: np.ndarray, max_size: int) -> np.ndarray:
    h, w = image.shape[:2]
    if max(h, w) <= max_size:
        return image
    scale = max_size / max(h, w)
    new_w, new_h = int(w * scale), int(h * scale)
    return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)


def normalize_image(image: np.ndarray) -> np.ndarray:
    """Normalize uint8 image to float32 in [0, 1]."""
    return image.astype(np.float32) / 255.0


def denormalize_image(image: np.ndarray) -> np.ndarray:
    """Convert float32 [0,1] back to uint8."""
    return np.clip(image * 255.0, 0, 255).astype(np.uint8)


def alpha_blend(foreground: np.ndarray, background: np.ndarray, alpha: float) -> np.ndarray:
    """Blend two same-shape images. alpha=1.0 means full foreground."""
    return cv2.addWeighted(foreground, alpha, background, 1.0 - alpha, 0)


def create_face_mask(image: np.ndarray, bbox: np.ndarray, margin: float = 0.1) -> np.ndarray:
    """Create soft elliptical mask around face bbox region."""
    h, w = image.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in bbox]

    # Add margin
    bw, bh = x2 - x1, y2 - y1
    mx, my = int(bw * margin), int(bh * margin)
    x1 = max(0, x1 - mx)
    y1 = max(0, y1 - my)
    x2 = min(w, x2 + mx)
    y2 = min(h, y2 + my)

    mask = np.zeros((h, w), dtype=np.uint8)
    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
    axes = ((x2 - x1) // 2, (y2 - y1) // 2)
    cv2.ellipse(mask, (cx, cy), axes, 0, 0, 360, 255, -1)

    # Soft edge via gaussian blur
    mask = cv2.GaussianBlur(mask, (31, 31), 0)
    return mask


def pil_to_cv2(pil_image) -> np.ndarray:
    import numpy as np
    rgb = np.array(pil_image)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def cv2_to_pil(cv2_image: np.ndarray):
    from PIL import Image
    rgb = cv2.cvtColor(cv2_image, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)
