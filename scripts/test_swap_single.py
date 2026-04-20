"""Test Level 3: Single-frame face swap (reference image + target image).

Run:
    python scripts/test_swap_single.py --source ref_face.jpg --target target_frame.jpg

Expected: outputs/test_swap_result.jpg with source face swapped onto target
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import argparse
import cv2
from pathlib import Path
from rich.console import Console

console = Console()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", "-s", required=True, help="Source reference face image")
    parser.add_argument("--target", "-t", required=True, help="Target frame/image")
    parser.add_argument("--models-dir", default="models", help="Models directory")
    parser.add_argument("--gpu", type=int, default=0, help="GPU ID")
    parser.add_argument("--enhance", action="store_true", help="Apply CodeFormer enhancement")
    parser.add_argument("--enhancer", default="gfpgan", choices=["codeformer", "gfpgan"],
                        help="Enhancer to use (default: gfpgan for speed)")
    args = parser.parse_args()

    console.rule("[bold cyan]DeepFace - Single Frame Swap Test[/bold cyan]")
    console.print(f"Source: {args.source}")
    console.print(f"Target: {args.target}")

    from src.face.detector import FaceDetector
    from src.face.aligner import FaceAligner
    from src.face.selector import FaceSelector
    from src.swap.inswapper import InSwapper
    from src.core.config import FaceSelectorConfig
    from src.utils.gpu_utils import get_onnx_providers

    models_dir = Path(args.models_dir)

    # Load components
    detector = FaceDetector(
        models_dir=models_dir,
        det_size=(640, 640),
        det_thresh=0.5,
        gpu_id=args.gpu,
    )
    aligner = FaceAligner(face_size=128)

    selector_cfg = FaceSelectorConfig()
    selector = FaceSelector(selector_cfg)

    providers = get_onnx_providers(["CUDAExecutionProvider", "CPUExecutionProvider"], args.gpu)
    swapper = InSwapper(
        model_path=models_dir / "inswapper" / "inswapper_128.onnx",
        providers=providers,
    )

    # 1. Source face embedding
    console.print("\n[bold]Step 1: Extracting source embedding...[/bold]")
    source_img = cv2.imread(args.source)
    if source_img is None:
        console.print(f"[red]Cannot read: {args.source}[/red]")
        return 1

    source_faces = detector.detect(source_img)
    if not source_faces:
        console.print("[red]No face in source image[/red]")
        return 1
    source_face = max(source_faces, key=lambda f: f.det_score)
    source_embedding = source_face.embedding.flatten()
    console.print(f"[green]✓ Source embedding (conf: {source_face.det_score:.3f})[/green]")

    # 2. Target frame
    console.print("\n[bold]Step 2: Detecting target face...[/bold]")
    target_img = cv2.imread(args.target)
    if target_img is None:
        console.print(f"[red]Cannot read: {args.target}[/red]")
        return 1

    target_faces = detector.detect(target_img)
    if not target_faces:
        console.print("[red]No face in target image[/red]")
        return 1
    target_face = selector.select(target_faces, target_img.shape)
    console.print(f"[green]✓ Target face (conf: {target_face.det_score:.3f})[/green]")

    # 3. Swap
    console.print("\n[bold]Step 3: Swapping face...[/bold]")
    result = swapper.swap(source_embedding, target_face, target_img, aligner)
    console.print("[green]✓ Swap complete[/green]")

    # 4. Optional enhancement
    if args.enhance:
        console.print(f"\n[bold]Step 4: Enhancing with {args.enhancer}...[/bold]")
        if args.enhancer == "gfpgan":
            from src.enhance.gfpgan_enhancer import GFPGANEnhancer
            enhancer = GFPGANEnhancer(
                model_path=models_dir / "gfpgan" / "GFPGANv1.4.pth",
                device=f"cuda:{args.gpu}",
            )
        else:
            from src.enhance.codeformer_enhancer import CodeFormerEnhancer
            enhancer = CodeFormerEnhancer(
                model_path=models_dir / "codeformer" / "codeformer.pth",
                device=f"cuda:{args.gpu}",
            )
        result = enhancer.enhance_frame_faces(result)
        console.print("[green]✓ Enhancement complete[/green]")

    # 5. Save comparison (source | target | result)
    out_dir = Path("outputs")
    out_dir.mkdir(exist_ok=True)

    # Resize to same height for side-by-side
    h = max(source_img.shape[0], target_img.shape[0], result.shape[0])
    def resize_h(img, h):
        r = h / img.shape[0]
        return cv2.resize(img, (int(img.shape[1] * r), h))

    comparison = cv2.hconcat([
        resize_h(source_img, h),
        resize_h(target_img, h),
        resize_h(result, h),
    ])

    # Add labels
    label_h = 30
    label_bar = 255 * cv2.imdecode(
        __import__("numpy").frombuffer(b"", __import__("numpy").uint8),
        cv2.IMREAD_COLOR,
    ) if False else 200 * cv2.ones((label_h, comparison.shape[1], 3), dtype="uint8")

    for text, x_frac in [("Source", 0.17), ("Target", 0.5), ("Result", 0.83)]:
        cx = int(comparison.shape[1] * x_frac)
        cv2.putText(label_bar, text, (cx - 30, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)

    final = cv2.vconcat([label_bar, comparison])

    out_path = str(out_dir / "test_swap_result.jpg")
    cv2.imwrite(out_path, final)

    # Also save just the result
    result_path = str(out_dir / "test_swap_result_only.jpg")
    cv2.imwrite(result_path, result)

    console.print(f"\n[bold green]✓ Comparison saved: {out_path}[/bold green]")
    console.print(f"[bold green]✓ Result only: {result_path}[/bold green]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
