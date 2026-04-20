from __future__ import annotations

import os
import shutil
import time
import uuid
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from rich.console import Console
from rich.progress import BarColumn, Progress, TaskProgressColumn, TextColumn, TimeElapsedColumn

from src.core.config import Config
from src.face.aligner import FaceAligner
from src.face.detector import FaceDetector
from src.face.selector import FaceSelector
from src.swap.inswapper import InSwapper
from src.temporal.smoother import TemporalSmoother
from src.utils.gpu_utils import get_device, get_onnx_providers
from src.video.assembler import assemble_video
from src.video.extractor import extract_audio, extract_frames, get_video_info

console = Console()


class PhotoPipeline:
    """Mode A pipeline: reference photo → video face swap.

    Steps:
    1. Load source reference image → detect face → store embedding
    2. Extract frames + audio from input video
    3. Per-frame: detect target face → swap → enhance → paste back
    4. Temporal smoothing
    5. Assemble output video with original audio
    6. Cleanup temp
    """

    def __init__(self, config: Config):
        self.config = config
        self.device = get_device(config.hardware.device, config.hardware.gpu_id)
        self.gpu_id = config.hardware.gpu_id

        # Initialize components (lazy-loaded inside each class)
        self.detector = FaceDetector(
            models_dir=config.get_models_dir(),
            det_size=tuple(config.face_detection.det_size),
            det_thresh=config.face_detection.det_thresh,
            gpu_id=self.gpu_id,
        )
        self.aligner = FaceAligner(face_size=128)
        self.selector = FaceSelector(config.face_selector)

        providers = get_onnx_providers(config.face_swap.onnx_providers, self.gpu_id)
        model_path = config.get_models_dir() / "inswapper" / "inswapper_128.onnx"
        self.swapper = InSwapper(model_path=model_path, providers=providers)

        self.enhancer = self._build_enhancer()
        self.smoother = TemporalSmoother(
            method=config.temporal.method,
            optical_flow_alpha=config.temporal.optical_flow_alpha,
        ) if config.temporal.enabled else None

    def _build_enhancer(self):
        cfg = self.config.face_enhancement
        if not cfg.enabled or cfg.model == "none":
            return None
        if cfg.model == "gfpgan":
            from src.enhance.gfpgan_enhancer import GFPGANEnhancer
            return GFPGANEnhancer(
                model_path=self.config.get_models_dir() / "gfpgan" / "GFPGANv1.4.pth",
                device=self.device,
                upscale=cfg.upscale,
            )
        else:  # codeformer
            from src.enhance.codeformer_enhancer import CodeFormerEnhancer
            return CodeFormerEnhancer(
                model_path=self.config.get_models_dir() / "codeformer" / "codeformer.pth",
                fidelity_weight=cfg.fidelity_weight,
                device=self.device,
                upscale=cfg.upscale,
            )

    def run(
        self,
        source_image_path: str,
        input_video_path: str,
        output_video_path: Optional[str] = None,
    ) -> str:
        """Run the full pipeline. Returns path to output video."""
        start_time = time.time()

        # ── Step 0: Paths ────────────────────────────────────────────
        temp_root = Path(self.config.get_temp_dir()) / f"run_{uuid.uuid4().hex[:8]}"
        frames_dir = temp_root / "frames"
        swapped_dir = temp_root / "swapped"
        smoothed_dir = temp_root / "smoothed"
        audio_path = temp_root / "audio.aac"

        frames_dir.mkdir(parents=True, exist_ok=True)
        swapped_dir.mkdir(parents=True, exist_ok=True)
        smoothed_dir.mkdir(parents=True, exist_ok=True)

        if output_video_path is None:
            out_dir = self.config.get_output_dir()
            out_dir.mkdir(parents=True, exist_ok=True)
            stem = Path(input_video_path).stem
            output_video_path = str(out_dir / f"{stem}_swapped.mp4")

        console.rule("[bold cyan]DeepFace - Photo Pipeline[/bold cyan]")
        console.print(f"Source: {source_image_path}")
        console.print(f"Video:  {input_video_path}")
        console.print(f"Output: {output_video_path}")

        # ── Step 1: Source face ──────────────────────────────────────
        console.print("\n[bold]Step 1/5: Extracting source face embedding...[/bold]")
        source_embedding = self._get_source_embedding(source_image_path)
        console.print("[green]✓ Source embedding ready[/green]")

        # ── Step 2: Extract video ────────────────────────────────────
        console.print("\n[bold]Step 2/5: Extracting video frames...[/bold]")
        video_info = get_video_info(input_video_path)
        fps = self.config.video.extract_fps or video_info["fps"]

        extract_frames(
            input_video_path,
            str(frames_dir),
            fps=self.config.video.extract_fps,
            frame_limit=self.config.video.frame_limit,
        )

        has_audio = False
        if self.config.video.preserve_audio and video_info["has_audio"]:
            has_audio = extract_audio(input_video_path, str(audio_path))

        # ── Step 3: Per-frame swap ───────────────────────────────────
        console.print("\n[bold]Step 3/5: Swapping faces...[/bold]")
        face_bboxes = self._process_frames(
            frames_dir=str(frames_dir),
            swapped_dir=str(swapped_dir),
            source_embedding=source_embedding,
        )

        # ── Step 4: Enhancement ──────────────────────────────────────
        if self.enhancer is not None:
            console.print("\n[bold]Step 4/5: Enhancing faces...[/bold]")
            self._enhance_frames(str(swapped_dir))
        else:
            console.print("\n[dim]Step 4/5: Enhancement disabled (skipping)[/dim]")

        # ── Step 4.5: Temporal smoothing ─────────────────────────────
        if self.smoother is not None and self.config.temporal.method in ("optical_flow", "both"):
            console.print("\n[bold]Temporal smoothing...[/bold]")
            self.smoother.smooth_frames(
                str(swapped_dir),
                str(smoothed_dir),
                face_bboxes=face_bboxes,
            )
            final_frames_dir = str(smoothed_dir)
        else:
            final_frames_dir = str(swapped_dir)

        # ── Step 5: Assemble output ──────────────────────────────────
        console.print("\n[bold]Step 5/5: Assembling output video...[/bold]")
        assemble_video(
            frames_dir=final_frames_dir,
            output_path=output_video_path,
            fps=fps,
            audio_path=str(audio_path) if has_audio else None,
            codec=self.config.video.output_codec,
            crf=self.config.video.output_crf,
            preset=self.config.video.output_preset,
        )

        # ── Cleanup ──────────────────────────────────────────────────
        shutil.rmtree(temp_root, ignore_errors=True)

        elapsed = time.time() - start_time
        console.rule(f"[bold green]Done in {elapsed:.1f}s[/bold green]")
        console.print(f"[bold green]Output: {output_video_path}[/bold green]")
        return output_video_path

    def _get_source_embedding(self, source_image_path: str) -> np.ndarray:
        """Detect face in source image and return 512-dim ArcFace embedding."""
        img = cv2.imread(source_image_path)
        if img is None:
            raise ValueError(f"Cannot read source image: {source_image_path}")

        face = self.detector.detect_single(img)
        if face is None:
            raise ValueError(f"No face detected in source image: {source_image_path}")

        if not hasattr(face, "embedding") or face.embedding is None:
            raise ValueError("Source face has no embedding. Ensure buffalo_l model is loaded correctly.")

        console.print(f"  Source face confidence: {face.det_score:.3f}")
        return face.embedding.flatten()

    def _process_frames(
        self,
        frames_dir: str,
        swapped_dir: str,
        source_embedding: np.ndarray,
    ) -> list:
        """Process each frame: detect → select → swap → save. Returns list of bboxes."""
        frame_paths = sorted(Path(frames_dir).glob("*.png"))
        face_bboxes = []
        skipped = 0

        with Progress(
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TaskProgressColumn(),
            TimeElapsedColumn(),
            console=console,
        ) as progress:
            task = progress.add_task("Swapping frames...", total=len(frame_paths))

            for fp in frame_paths:
                frame = cv2.imread(str(fp))
                if frame is None:
                    face_bboxes.append(None)
                    progress.advance(task)
                    continue

                faces = self.detector.detect(frame)

                if not faces:
                    # No face detected: write original frame
                    cv2.imwrite(str(Path(swapped_dir) / fp.name), frame)
                    face_bboxes.append(None)
                    skipped += 1
                    progress.advance(task)
                    continue

                # Select target face (with tracking)
                target_face = self.selector.select_with_tracking(
                    faces, frame_shape=frame.shape
                )

                if target_face is None:
                    cv2.imwrite(str(Path(swapped_dir) / fp.name), frame)
                    face_bboxes.append(None)
                    progress.advance(task)
                    continue

                # Swap
                result_frame = self.swapper.swap(
                    source_embedding=source_embedding,
                    target_face=target_face,
                    target_frame=frame,
                    aligner=self.aligner,
                )

                cv2.imwrite(str(Path(swapped_dir) / fp.name), result_frame)
                face_bboxes.append(
                    target_face.bbox.copy() if hasattr(target_face, "bbox") else None
                )
                progress.advance(task)

        if skipped > 0:
            console.print(f"  [yellow]{skipped} frames had no detectable face (written as-is)[/yellow]")

        return face_bboxes

    def _enhance_frames(self, swapped_dir: str) -> None:
        """In-place face enhancement on all swapped frames."""
        frame_paths = sorted(Path(swapped_dir).glob("*.png"))

        with Progress(
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TaskProgressColumn(),
            TimeElapsedColumn(),
            console=console,
        ) as progress:
            task = progress.add_task("Enhancing frames...", total=len(frame_paths))

            for fp in frame_paths:
                frame = cv2.imread(str(fp))
                if frame is None:
                    progress.advance(task)
                    continue
                enhanced = self.enhancer.enhance_frame_faces(frame)
                cv2.imwrite(str(fp), enhanced)
                progress.advance(task)
