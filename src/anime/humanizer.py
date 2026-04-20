from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import numpy as np
from rich.console import Console

from src.anime.prompts import build_prompt

console = Console()


class AnimeHumanizer:
    """Converts anime character image to photorealistic human face.

    Architecture:
    - SDXL base model (fp16) for generation
    - IP-Adapter FaceID-PlusV2: conditions on face identity embedding
    - Optional: Depth ControlNet for structural preservation

    VRAM requirements:
    - SDXL alone: ~8GB
    - SDXL + IP-Adapter: ~14-18GB
    - cpu_offload=True: Works on any VRAM but very slow (~5-10 min/image)

    Note: This module requires 5070Ti or 4090 for practical use.
    For development/debugging with cpu_offload=True on small GPUs.
    """

    def __init__(
        self,
        models_dir: str | Path,
        device: str = "cuda:0",
        num_inference_steps: int = 30,
        guidance_scale: float = 7.5,
        ip_adapter_scale: float = 0.8,
        use_controlnet: bool = False,
        output_resolution: int = 1024,
        cpu_offload: bool = False,
        seed: int = 42,
    ):
        self.models_dir = Path(models_dir)
        self.device = device
        self.num_inference_steps = num_inference_steps
        self.guidance_scale = guidance_scale
        self.ip_adapter_scale = ip_adapter_scale
        self.use_controlnet = use_controlnet
        self.output_resolution = output_resolution
        self.cpu_offload = cpu_offload
        self.seed = seed

        self._pipe = None
        self._face_analyzer = None

    def _load(self) -> None:
        if self._pipe is not None:
            return

        console.print("[cyan]Loading anime humanization models (this may take a moment)...[/cyan]")

        try:
            import torch
            from diffusers import StableDiffusionXLPipeline, DDIMScheduler
        except ImportError:
            raise ImportError(
                "diffusers not installed.\n"
                "Run: pip install diffusers==0.29.2 transformers==4.41.2 accelerate==0.30.0"
            )

        try:
            from ip_adapter import IPAdapterFaceIDPlusXL
        except ImportError:
            raise ImportError(
                "IP-Adapter not installed.\n"
                "Run: git clone https://github.com/tencent-ailab/IP-Adapter && "
                "pip install -e ./IP-Adapter"
            )

        sdxl_path = self.models_dir / "sdxl" / "stable-diffusion-xl-base-1.0"
        if not sdxl_path.exists():
            raise FileNotFoundError(
                f"SDXL model not found: {sdxl_path}\n"
                "Run: python scripts/download_models.py --model sdxl_base"
            )

        ip_adapter_path = self.models_dir / "ip_adapter" / "ip-adapter-faceid-plusv2_sdxl.bin"
        if not ip_adapter_path.exists():
            raise FileNotFoundError(
                f"IP-Adapter model not found: {ip_adapter_path}\n"
                "Run: python scripts/download_models.py --model ip_adapter_faceid_plusv2"
            )

        torch_dtype = torch.float16

        # Load SDXL base pipeline
        pipe = StableDiffusionXLPipeline.from_pretrained(
            str(sdxl_path),
            torch_dtype=torch_dtype,
            variant="fp16",
            use_safetensors=True,
        )
        pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)

        if self.cpu_offload:
            pipe.enable_model_cpu_offload()
            console.print("[yellow]CPU offload enabled (slow, for development only)[/yellow]")
        else:
            pipe = pipe.to(self.device)

        # Load IP-Adapter FaceID PlusV2
        image_encoder_path = str(self.models_dir / "ip_adapter" / "image_encoder")
        self._ip_model = IPAdapterFaceIDPlusXL(
            pipe,
            image_encoder_path=image_encoder_path,
            ip_ckpt=str(ip_adapter_path),
            device=self.device,
            num_tokens=16,
        )

        self._pipe = pipe

        # Load InsightFace for face embedding extraction
        try:
            from insightface.app import FaceAnalysis
            self._face_analyzer = FaceAnalysis(
                name="buffalo_l",
                root=str(self.models_dir / "insightface"),
                providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
            )
            self._face_analyzer.prepare(ctx_id=0, det_size=(640, 640))
        except Exception as e:
            console.print(f"[yellow]InsightFace load failed (anime detection may fail): {e}[/yellow]")
            self._face_analyzer = None

        console.print("[green]✓ AnimeHumanizer ready[/green]")

    def humanize(
        self,
        anime_image_path: str,
        output_path: Optional[str] = None,
        extra_positive: str = "",
        extra_negative: str = "",
    ) -> np.ndarray:
        """Convert anime character image to realistic human face.

        Args:
            anime_image_path: Path to anime character image.
            output_path: Optional path to save result PNG.
            extra_positive: Additional positive prompt tokens.
            extra_negative: Additional negative prompt tokens.

        Returns:
            Realistic face as BGR numpy array.
        """
        self._load()

        from PIL import Image
        import torch
        import cv2

        anime_img = Image.open(anime_image_path).convert("RGB")

        # Try to extract face ID embedding from anime image
        face_id_embeds = self._extract_face_embedding(anime_image_path)

        # Build prompts
        positive, negative = build_prompt(
            extra_positive=extra_positive,
            extra_negative=extra_negative,
        )

        # Generate
        generator = torch.Generator(device=self.device).manual_seed(self.seed)

        images = self._ip_model.generate(
            prompt=positive,
            negative_prompt=negative,
            face_image=anime_img,
            faceid_embeds=face_id_embeds,
            shortcut=True,  # Use FaceID PlusV2's shortcut for better identity
            s_scale=self.ip_adapter_scale,
            num_samples=1,
            width=self.output_resolution,
            height=self.output_resolution,
            num_inference_steps=self.num_inference_steps,
            guidance_scale=self.guidance_scale,
            generator=generator,
        )

        result_pil = images[0]

        if output_path:
            result_pil.save(output_path)
            console.print(f"[green]✓ Humanized face saved: {output_path}[/green]")

        # Convert to BGR numpy for downstream pipeline
        result_np = np.array(result_pil)
        result_bgr = cv2.cvtColor(result_np, cv2.COLOR_RGB2BGR)
        return result_bgr

    def _extract_face_embedding(self, image_path: str) -> "torch.Tensor":
        """Extract ArcFace embedding from anime image (may fail if anime face not detected)."""
        import torch
        import cv2

        if self._face_analyzer is None:
            # Return zero embedding as fallback (IP-Adapter uses CLIP instead)
            return torch.zeros(1, 512).to(self.device)

        img = cv2.imread(image_path)
        if img is None:
            return torch.zeros(1, 512).to(self.device)

        faces = self._face_analyzer.get(img)
        if not faces:
            console.print(
                "[yellow]No face detected in anime image (using CLIP-only mode).[/yellow]\n"
                "[yellow]For better results, use a clear front-facing anime portrait.[/yellow]"
            )
            return torch.zeros(1, 512).to(self.device)

        # Use highest confidence face
        face = max(faces, key=lambda f: f.det_score)
        embedding = torch.tensor(face.embedding).unsqueeze(0).to(self.device)
        console.print(f"[green]✓ Anime face embedding extracted (conf: {face.det_score:.3f})[/green]")
        return embedding
