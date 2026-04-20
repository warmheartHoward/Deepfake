from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import yaml


@dataclass
class PathsConfig:
    project_root: str = "D:/Projects/Deepfake"
    models_dir: str = "D:/Projects/Deepfake/models"
    temp_dir: str = "D:/Projects/Deepfake/temp"
    output_dir: str = "D:/Projects/Deepfake/outputs"


@dataclass
class FaceDetectionConfig:
    model: str = "buffalo_l"
    det_size: List[int] = field(default_factory=lambda: [640, 640])
    det_thresh: float = 0.5


@dataclass
class FaceSelectorConfig:
    strategy: str = "largest"  # largest | center | highest_confidence | index
    face_index: int = 0
    track_embeddings: bool = True
    embedding_threshold: float = 0.4


@dataclass
class FaceSwapConfig:
    model: str = "inswapper_128"
    onnx_providers: List[str] = field(
        default_factory=lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"]
    )


@dataclass
class FaceEnhancementConfig:
    enabled: bool = True
    model: str = "codeformer"  # codeformer | gfpgan | none
    fidelity_weight: float = 0.7
    upscale: int = 1


@dataclass
class TemporalConfig:
    enabled: bool = True
    method: str = "embedding"  # embedding | optical_flow | both
    optical_flow_alpha: float = 0.85


@dataclass
class VideoConfig:
    extract_fps: Optional[float] = None
    output_codec: str = "libx264"
    output_crf: int = 18
    output_preset: str = "slow"
    preserve_audio: bool = True
    frame_limit: Optional[int] = None


@dataclass
class AnimeConfig:
    num_inference_steps: int = 30
    guidance_scale: float = 7.5
    ip_adapter_scale: float = 0.8
    use_controlnet: bool = False
    output_resolution: int = 1024
    cpu_offload: bool = False
    seed: int = 42


@dataclass
class HardwareConfig:
    device: str = "cuda"
    gpu_id: int = 0
    fp16: bool = True
    batch_size: int = 1
    multi_gpu: bool = False
    gpu_ids: List[int] = field(default_factory=lambda: [0])
    strategy: str = "frame_parallel"


@dataclass
class Config:
    mode: str = "photo"
    paths: PathsConfig = field(default_factory=PathsConfig)
    source_image: Optional[str] = None
    anime_image: Optional[str] = None
    input_video: Optional[str] = None
    output_video: Optional[str] = None
    face_detection: FaceDetectionConfig = field(default_factory=FaceDetectionConfig)
    face_selector: FaceSelectorConfig = field(default_factory=FaceSelectorConfig)
    face_swap: FaceSwapConfig = field(default_factory=FaceSwapConfig)
    face_enhancement: FaceEnhancementConfig = field(default_factory=FaceEnhancementConfig)
    temporal: TemporalConfig = field(default_factory=TemporalConfig)
    video: VideoConfig = field(default_factory=VideoConfig)
    anime: AnimeConfig = field(default_factory=AnimeConfig)
    hardware: HardwareConfig = field(default_factory=HardwareConfig)

    @classmethod
    def from_yaml(cls, path: str) -> "Config":
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        return cls._from_dict(data or {})

    @classmethod
    def _from_dict(cls, data: dict) -> "Config":
        cfg = cls()
        cfg.mode = data.get("mode", cfg.mode)
        cfg.source_image = data.get("source_image", cfg.source_image)
        cfg.anime_image = data.get("anime_image", cfg.anime_image)
        cfg.input_video = data.get("input_video", cfg.input_video)
        cfg.output_video = data.get("output_video", cfg.output_video)

        if "paths" in data:
            p = data["paths"]
            cfg.paths = PathsConfig(
                project_root=p.get("project_root", cfg.paths.project_root),
                models_dir=p.get("models_dir", cfg.paths.models_dir),
                temp_dir=p.get("temp_dir", cfg.paths.temp_dir),
                output_dir=p.get("output_dir", cfg.paths.output_dir),
            )
        if "face_detection" in data:
            d = data["face_detection"]
            cfg.face_detection = FaceDetectionConfig(
                model=d.get("model", cfg.face_detection.model),
                det_size=d.get("det_size", cfg.face_detection.det_size),
                det_thresh=d.get("det_thresh", cfg.face_detection.det_thresh),
            )
        if "face_selector" in data:
            d = data["face_selector"]
            cfg.face_selector = FaceSelectorConfig(
                strategy=d.get("strategy", cfg.face_selector.strategy),
                face_index=d.get("face_index", cfg.face_selector.face_index),
                track_embeddings=d.get("track_embeddings", cfg.face_selector.track_embeddings),
                embedding_threshold=d.get("embedding_threshold", cfg.face_selector.embedding_threshold),
            )
        if "face_swap" in data:
            d = data["face_swap"]
            cfg.face_swap = FaceSwapConfig(
                model=d.get("model", cfg.face_swap.model),
                onnx_providers=d.get("onnx_providers", cfg.face_swap.onnx_providers),
            )
        if "face_enhancement" in data:
            d = data["face_enhancement"]
            cfg.face_enhancement = FaceEnhancementConfig(
                enabled=d.get("enabled", cfg.face_enhancement.enabled),
                model=d.get("model", cfg.face_enhancement.model),
                fidelity_weight=d.get("fidelity_weight", cfg.face_enhancement.fidelity_weight),
                upscale=d.get("upscale", cfg.face_enhancement.upscale),
            )
        if "temporal" in data:
            d = data["temporal"]
            cfg.temporal = TemporalConfig(
                enabled=d.get("enabled", cfg.temporal.enabled),
                method=d.get("method", cfg.temporal.method),
                optical_flow_alpha=d.get("optical_flow_alpha", cfg.temporal.optical_flow_alpha),
            )
        if "video" in data:
            d = data["video"]
            cfg.video = VideoConfig(
                extract_fps=d.get("extract_fps", cfg.video.extract_fps),
                output_codec=d.get("output_codec", cfg.video.output_codec),
                output_crf=d.get("output_crf", cfg.video.output_crf),
                output_preset=d.get("output_preset", cfg.video.output_preset),
                preserve_audio=d.get("preserve_audio", cfg.video.preserve_audio),
                frame_limit=d.get("frame_limit", cfg.video.frame_limit),
            )
        if "anime" in data:
            d = data["anime"]
            cfg.anime = AnimeConfig(
                num_inference_steps=d.get("num_inference_steps", cfg.anime.num_inference_steps),
                guidance_scale=d.get("guidance_scale", cfg.anime.guidance_scale),
                ip_adapter_scale=d.get("ip_adapter_scale", cfg.anime.ip_adapter_scale),
                use_controlnet=d.get("use_controlnet", cfg.anime.use_controlnet),
                output_resolution=d.get("output_resolution", cfg.anime.output_resolution),
                cpu_offload=d.get("cpu_offload", cfg.anime.cpu_offload),
                seed=d.get("seed", cfg.anime.seed),
            )
        if "hardware" in data:
            d = data["hardware"]
            cfg.hardware = HardwareConfig(
                device=d.get("device", cfg.hardware.device),
                gpu_id=d.get("gpu_id", cfg.hardware.gpu_id),
                fp16=d.get("fp16", cfg.hardware.fp16),
                batch_size=d.get("batch_size", cfg.hardware.batch_size),
                multi_gpu=d.get("multi_gpu", cfg.hardware.multi_gpu),
                gpu_ids=d.get("gpu_ids", cfg.hardware.gpu_ids),
                strategy=d.get("strategy", cfg.hardware.strategy),
            )
        return cfg

    def merge_yaml(self, path: str) -> "Config":
        """Merge an override yaml on top of this config (for pipeline_photo.yaml etc.)."""
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        merged = self._from_dict({**self._to_dict(), **data})
        return merged

    def _to_dict(self) -> dict:
        import dataclasses
        return dataclasses.asdict(self)

    def get_models_dir(self) -> Path:
        return Path(self.paths.models_dir)

    def get_temp_dir(self) -> Path:
        return Path(self.paths.temp_dir)

    def get_output_dir(self) -> Path:
        return Path(self.paths.output_dir)
