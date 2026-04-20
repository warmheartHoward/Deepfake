from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np

from rich.console import Console
from rich.progress import track

console = Console()


class TemporalSmoother:
    """Reduces frame-to-frame flicker in swapped face regions.

    Two strategies (configurable):
    - 'embedding': lightweight, tracks face embedding stability
    - 'optical_flow': optical flow warping + alpha blend between consecutive frames
    - 'both': apply both
    """

    def __init__(
        self,
        method: str = "embedding",
        optical_flow_alpha: float = 0.85,
    ):
        self.method = method
        self.alpha = optical_flow_alpha

    def smooth_frames(
        self,
        frames_dir: str,
        output_dir: str,
        face_bboxes: Optional[List[Optional[np.ndarray]]] = None,
    ) -> None:
        """Apply temporal smoothing to a sequence of frames on disk.

        Args:
            frames_dir: Directory with %06d.png swapped frames (sorted).
            output_dir: Directory to write smoothed frames.
            face_bboxes: List of face bboxes per frame for masking. None = full frame.
        """
        import os
        os.makedirs(output_dir, exist_ok=True)

        frame_paths = sorted(Path(frames_dir).glob("*.png"))
        if not frame_paths:
            console.print("[yellow]No frames to smooth[/yellow]")
            return

        if self.method == "embedding":
            # Embedding smoothing happens at the swap stage, not post-hoc on frames.
            # Here, just copy frames over (the work was done during pipeline).
            for fp in frame_paths:
                out = Path(output_dir) / fp.name
                if not out.exists():
                    import shutil
                    shutil.copy2(fp, out)
            return

        if self.method in ("optical_flow", "both"):
            self._optical_flow_smooth(frame_paths, output_dir, face_bboxes)

    def _optical_flow_smooth(
        self,
        frame_paths: List[Path],
        output_dir: str,
        face_bboxes: Optional[List[Optional[np.ndarray]]],
    ) -> None:
        """Smooth using optical flow + weighted alpha blend between consecutive frames."""
        prev_frame = None
        prev_gray = None

        for i, fp in enumerate(track(frame_paths, description="Smoothing frames...")):
            curr_frame = cv2.imread(str(fp))
            if curr_frame is None:
                continue

            out_path = str(Path(output_dir) / fp.name)

            if prev_frame is None:
                cv2.imwrite(out_path, curr_frame)
                prev_frame = curr_frame
                prev_gray = cv2.cvtColor(curr_frame, cv2.COLOR_BGR2GRAY)
                continue

            curr_gray = cv2.cvtColor(curr_frame, cv2.COLOR_BGR2GRAY)

            # Compute dense optical flow (Farneback)
            flow = cv2.calcOpticalFlowFarneback(
                prev_gray, curr_gray,
                None,
                pyr_scale=0.5,
                levels=3,
                winsize=15,
                iterations=3,
                poly_n=5,
                poly_sigma=1.2,
                flags=0,
            )

            # Warp prev_frame forward using flow
            h, w = curr_frame.shape[:2]
            map_x = np.float32([[x + flow[y, x, 0] for x in range(w)] for y in range(h)])
            map_y = np.float32([[y + flow[y, x, 1] for x in range(w)] for y in range(h)])
            warped_prev = cv2.remap(prev_frame, map_x, map_y, cv2.INTER_LINEAR)

            # Alpha blend: mostly current frame, slight smoothing from warped prev
            if face_bboxes and i < len(face_bboxes) and face_bboxes[i] is not None:
                # Apply blending only in face region
                smoothed = curr_frame.copy()
                bbox = face_bboxes[i].astype(int)
                x1, y1, x2, y2 = max(0, bbox[0]), max(0, bbox[1]), min(w, bbox[2]), min(h, bbox[3])
                roi_curr = curr_frame[y1:y2, x1:x2].astype(np.float32)
                roi_prev = warped_prev[y1:y2, x1:x2].astype(np.float32)
                roi_blended = roi_curr * self.alpha + roi_prev * (1 - self.alpha)
                smoothed[y1:y2, x1:x2] = np.clip(roi_blended, 0, 255).astype(np.uint8)
            else:
                smoothed = cv2.addWeighted(curr_frame, self.alpha, warped_prev, 1 - self.alpha, 0)

            cv2.imwrite(out_path, smoothed)
            prev_frame = smoothed
            prev_gray = cv2.cvtColor(smoothed, cv2.COLOR_BGR2GRAY)
