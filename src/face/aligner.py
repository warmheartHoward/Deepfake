from __future__ import annotations

import cv2
import numpy as np
from typing import Tuple


# Standard 5-point facial landmark template for 128x128 alignment
# (left eye, right eye, nose tip, left mouth corner, right mouth corner)
ARCFACE_TEMPLATE_128 = np.array([
    [38.29, 51.70],
    [89.71, 51.70],
    [64.00, 76.61],
    [42.23, 99.38],
    [85.77, 99.38],
], dtype=np.float32)

# 512x512 version (scale up by 4)
ARCFACE_TEMPLATE_512 = ARCFACE_TEMPLATE_128 * 4.0


class FaceAligner:
    """Handles face alignment (crop) and paste-back into original frame."""

    def __init__(self, face_size: int = 128):
        self.face_size = face_size
        if face_size == 128:
            self.template = ARCFACE_TEMPLATE_128
        else:
            scale = face_size / 128.0
            self.template = ARCFACE_TEMPLATE_128 * scale

    def align(self, image_bgr: np.ndarray, face) -> Tuple[np.ndarray, np.ndarray]:
        """Extract aligned face crop from image using 5-point keypoints.

        Returns:
            (aligned_face, transform_matrix)
            aligned_face: (face_size, face_size, 3) BGR uint8
            transform_matrix: 2x3 affine matrix for paste-back
        """
        kps = face.kps.astype(np.float32)
        M, _ = cv2.estimateAffinePartial2D(
            kps,
            self.template,
            method=cv2.RANSAC,
            ransacReprojThreshold=100,
        )
        if M is None:
            # Fallback: use bounding box crop with resize
            x1, y1, x2, y2 = [int(v) for v in face.bbox]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(image_bgr.shape[1], x2), min(image_bgr.shape[0], y2)
            crop = image_bgr[y1:y2, x1:x2]
            aligned = cv2.resize(crop, (self.face_size, self.face_size))
            # Return identity-like matrix with the crop position
            scale_x = (x2 - x1) / self.face_size
            scale_y = (y2 - y1) / self.face_size
            M = np.array([[scale_x, 0, x1], [0, scale_y, y1]], dtype=np.float32)
            return aligned, M

        aligned = cv2.warpAffine(
            image_bgr,
            M,
            (self.face_size, self.face_size),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT,
        )
        return aligned, M

    def paste_back(
        self,
        swapped_face: np.ndarray,
        original_frame: np.ndarray,
        transform_matrix: np.ndarray,
        use_seamless: bool = True,
    ) -> np.ndarray:
        """Paste swapped_face back into original_frame using the inverse transform.

        Args:
            swapped_face: (face_size, face_size, 3) BGR uint8 - the swapped/enhanced face.
            original_frame: Full frame BGR uint8.
            transform_matrix: 2x3 affine matrix from align().
            use_seamless: Use cv2.seamlessClone for natural blending (recommended).

        Returns:
            frame with swapped face blended in.
        """
        h, w = original_frame.shape[:2]

        # Invert the affine transform
        M_inv = cv2.invertAffineTransform(transform_matrix)

        # Warp swapped face back to original frame coordinates
        warped = cv2.warpAffine(
            swapped_face,
            M_inv,
            (w, h),
            flags=cv2.INTER_LINEAR,
        )

        # Create mask: ellipse covering the face area in the original frame coords
        face_mask = np.zeros((self.face_size, self.face_size), dtype=np.uint8)
        center = (self.face_size // 2, self.face_size // 2)
        axes = (self.face_size // 2 - 4, self.face_size // 2 - 4)
        cv2.ellipse(face_mask, center, axes, 0, 0, 360, 255, -1)
        # Smooth the mask edges
        face_mask = cv2.GaussianBlur(face_mask, (21, 21), 11)

        # Warp mask to original frame coordinates
        mask_warped = cv2.warpAffine(
            face_mask,
            M_inv,
            (w, h),
            flags=cv2.INTER_LINEAR,
        )

        # Find center of pasted face in original frame for seamlessClone
        if use_seamless:
            result = self._seamless_blend(warped, original_frame, mask_warped)
        else:
            result = self._alpha_blend(warped, original_frame, mask_warped)

        return result

    def _seamless_blend(
        self,
        warped: np.ndarray,
        original: np.ndarray,
        mask_warped: np.ndarray,
    ) -> np.ndarray:
        """Use cv2.seamlessClone for natural skin blending."""
        # Find center of the mask region
        ys, xs = np.where(mask_warped > 10)
        if len(xs) == 0:
            return original

        cx = int(np.mean(xs))
        cy = int(np.mean(ys))

        # seamlessClone needs uint8 mask
        mask_u8 = (mask_warped > 10).astype(np.uint8) * 255

        try:
            result = cv2.seamlessClone(
                warped,
                original,
                mask_u8,
                (cx, cy),
                cv2.MIXED_CLONE,
            )
        except Exception:
            # Fallback to alpha blend if seamlessClone fails (e.g. face near border)
            result = self._alpha_blend(warped, original, mask_warped)

        return result

    def _alpha_blend(
        self,
        warped: np.ndarray,
        original: np.ndarray,
        mask_warped: np.ndarray,
    ) -> np.ndarray:
        """Simple alpha blend using the mask as alpha channel."""
        alpha = mask_warped.astype(np.float32)[:, :, np.newaxis] / 255.0
        blended = warped.astype(np.float32) * alpha + original.astype(np.float32) * (1 - alpha)
        return np.clip(blended, 0, 255).astype(np.uint8)
