from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch

from rich.console import Console

console = Console()


class CodeFormerEnhancer:
    """Face enhancement using CodeFormer.

    CodeFormer requires installation from source:
        git clone https://github.com/sczhou/CodeFormer
        pip install -e ./CodeFormer

    Usage:
        enhancer = CodeFormerEnhancer(
            model_path="models/codeformer/codeformer.pth",
            fidelity_weight=0.7,  # 0.0=max enhance, 1.0=max fidelity
            device="cuda:0",
        )
        enhanced = enhancer.enhance(face_bgr)
    """

    def __init__(
        self,
        model_path: str | Path,
        fidelity_weight: float = 0.7,
        device: str = "cuda:0",
        upscale: int = 1,
    ):
        self.model_path = Path(model_path)
        self.fidelity_weight = fidelity_weight
        self.device = device
        self.upscale = upscale
        self._net = None
        self._face_helper = None

    def _load(self) -> None:
        if self._net is not None:
            return

        if not self.model_path.exists():
            raise FileNotFoundError(
                f"CodeFormer model not found: {self.model_path}\n"
                f"Run: python scripts/download_models.py --model codeformer"
            )

        try:
            from basicsr.utils.registry import ARCH_REGISTRY
        except ImportError:
            raise ImportError(
                "basicsr not installed (required by CodeFormer).\n"
                "Run: pip install basicsr==1.4.2"
            )

        try:
            from facexlib.utils.face_restoration_helper import FaceRestoreHelper
        except ImportError:
            raise ImportError(
                "facexlib not installed.\n"
                "Run: pip install facexlib==0.3.0"
            )

        # Load CodeFormer network
        # CodeFormer must be installed (pip install -e ./CodeFormer) for this import
        try:
            from codeformer.basicsr.archs.codeformer_arch import CodeFormer
        except ImportError:
            # Try alternate import path
            try:
                from basicsr.archs.codeformer_arch import CodeFormer
            except ImportError:
                raise ImportError(
                    "CodeFormer architecture not found.\n"
                    "Install CodeFormer: git clone https://github.com/sczhou/CodeFormer && pip install -e ./CodeFormer"
                )

        device = torch.device(self.device if torch.cuda.is_available() else "cpu")

        self._net = CodeFormer(
            dim_embd=512,
            codebook_size=1024,
            n_head=8,
            n_layers=9,
            connect_list=["32", "64", "128", "256"],
        ).to(device)

        checkpoint = torch.load(str(self.model_path), map_location=device)
        if "params_ema" in checkpoint:
            self._net.load_state_dict(checkpoint["params_ema"])
        else:
            self._net.load_state_dict(checkpoint["params"])
        self._net.eval()

        self._face_helper = FaceRestoreHelper(
            upscale_factor=self.upscale,
            face_size=512,
            crop_ratio=(1, 1),
            det_model="retinaface_resnet50",
            save_ext="png",
            use_parse=True,
            device=device,
        )
        self._device = device
        console.print("[green]✓ CodeFormer loaded[/green]")

    def enhance_frame_faces(
        self,
        frame_bgr: np.ndarray,
    ) -> np.ndarray:
        """Detect and enhance all faces in a frame. Returns enhanced frame."""
        self._load()

        self._face_helper.clean_all()
        self._face_helper.read_image(frame_bgr)
        self._face_helper.get_face_landmarks_5(only_center_face=False, resize=640, eye_dist_threshold=5)
        self._face_helper.align_warp_face()

        if not self._face_helper.cropped_faces:
            return frame_bgr

        # Process each detected face
        for cropped_face in self._face_helper.cropped_faces:
            face_t = _img2tensor(cropped_face, bgr2rgb=True, float32=True)
            face_t = face_t.unsqueeze(0).to(self._device)

            with torch.no_grad():
                output = self._net(face_t, w=self.fidelity_weight, adain=True)[0]
                restored = _tensor2img(output, rgb2bgr=True, min_max=(-1, 1))

            self._face_helper.add_restored_face(restored.astype(np.uint8))

        self._face_helper.get_inverse_affine(None)
        result = self._face_helper.paste_faces_to_input_image()
        return result


def _img2tensor(img, bgr2rgb=True, float32=True):
    """Convert numpy image to PyTorch tensor."""
    if bgr2rgb:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img.astype(np.float32) / 255.0
    img = torch.from_numpy(img.transpose(2, 0, 1))
    if float32:
        img = img.float()
    return img * 2.0 - 1.0  # normalize to [-1, 1]


def _tensor2img(tensor, rgb2bgr=True, out_type=np.uint8, min_max=(-1, 1)):
    """Convert PyTorch tensor to numpy image."""
    tensor = tensor.squeeze().float().cpu().clamp_(*min_max)
    tensor = (tensor - min_max[0]) / (min_max[1] - min_max[0])
    img_np = tensor.numpy().transpose(1, 2, 0)
    if rgb2bgr:
        img_np = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
    if out_type == np.uint8:
        img_np = (img_np * 255.0).round().astype(np.uint8)
    return img_np
