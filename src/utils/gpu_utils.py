from __future__ import annotations

import os
from typing import List, Optional

from rich.console import Console

console = Console()


def get_device(device: str = "cuda", gpu_id: int = 0) -> str:
    """Return torch device string, falling back to CPU if CUDA unavailable."""
    if device == "cuda":
        try:
            import torch
            if torch.cuda.is_available():
                return f"cuda:{gpu_id}"
            else:
                console.print("[yellow]CUDA not available, falling back to CPU[/yellow]")
                return "cpu"
        except ImportError:
            return "cpu"
    return "cpu"


def get_vram_info(gpu_id: int = 0) -> dict:
    """Return VRAM total/free/used in MB."""
    try:
        import torch
        if not torch.cuda.is_available():
            return {"total": 0, "free": 0, "used": 0}
        props = torch.cuda.get_device_properties(gpu_id)
        total = props.total_memory // (1024 ** 2)
        reserved = torch.cuda.memory_reserved(gpu_id) // (1024 ** 2)
        allocated = torch.cuda.memory_allocated(gpu_id) // (1024 ** 2)
        free = total - reserved
        return {"total": total, "free": free, "used": allocated, "reserved": reserved}
    except Exception:
        return {"total": 0, "free": 0, "used": 0}


def print_gpu_info() -> None:
    try:
        import torch
        if not torch.cuda.is_available():
            console.print("[yellow]No CUDA GPU available[/yellow]")
            return
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            vram = props.total_memory // (1024 ** 2)
            console.print(f"[green]GPU {i}: {props.name} | {vram} MB VRAM[/green]")
    except ImportError:
        console.print("[yellow]PyTorch not installed[/yellow]")


def get_onnx_providers(providers: List[str], gpu_id: int = 0) -> List:
    """Build onnxruntime provider list with device_id set."""
    result = []
    for p in providers:
        if p == "CUDAExecutionProvider":
            result.append(("CUDAExecutionProvider", {"device_id": gpu_id}))
        elif p == "TensorrtExecutionProvider":
            result.append(("TensorrtExecutionProvider", {"device_id": gpu_id}))
        else:
            result.append(p)
    return result


def worker_process(frame_paths: List[str], source_embedding, gpu_id: int, config, output_dir: str) -> None:
    """Multi-GPU worker: process a chunk of frames on a specific GPU.

    Called via multiprocessing.Pool.starmap() for 8x4090 inference.
    Each worker loads models onto its assigned GPU and processes its frame chunk.
    """
    import torch
    torch.cuda.set_device(gpu_id)

    # Import here to avoid issues before spawn
    from src.face.detector import FaceDetector
    from src.swap.inswapper import InSwapper
    from src.face.aligner import FaceAligner
    import cv2
    import os

    detector = FaceDetector(
        models_dir=config.get_models_dir(),
        det_size=tuple(config.face_detection.det_size),
        det_thresh=config.face_detection.det_thresh,
        gpu_id=gpu_id,
    )
    swapper = InSwapper(
        model_path=str(config.get_models_dir() / "inswapper" / "inswapper_128.onnx"),
        providers=get_onnx_providers(config.face_swap.onnx_providers, gpu_id),
    )
    aligner = FaceAligner()

    for frame_path in frame_paths:
        frame = cv2.imread(frame_path)
        if frame is None:
            continue
        faces = detector.detect(frame)
        if not faces:
            cv2.imwrite(os.path.join(output_dir, os.path.basename(frame_path)), frame)
            continue
        from src.face.selector import FaceSelector
        selector = FaceSelector(config.face_selector)
        target_face = selector.select(faces)
        swapped_frame = swapper.swap(source_embedding, target_face, frame, aligner)
        cv2.imwrite(os.path.join(output_dir, os.path.basename(frame_path)), swapped_frame)


def run_parallel_swap(
    frames_dir: str,
    source_embedding,
    config,
    output_dir: str,
) -> None:
    """Dispatch frames across multiple GPUs using multiprocessing."""
    import multiprocessing as mp
    from glob import glob

    gpu_ids = config.hardware.gpu_ids
    frame_paths = sorted(glob(os.path.join(frames_dir, "*.png")))

    if not frame_paths:
        raise ValueError(f"No PNG frames found in {frames_dir}")

    # Split frames into equal chunks per GPU
    chunks = [frame_paths[i::len(gpu_ids)] for i in range(len(gpu_ids))]

    ctx = mp.get_context("spawn")  # Required on Windows
    with ctx.Pool(processes=len(gpu_ids)) as pool:
        pool.starmap(
            worker_process,
            [(chunk, source_embedding, gpu_id, config, output_dir)
             for chunk, gpu_id in zip(chunks, gpu_ids)],
        )
