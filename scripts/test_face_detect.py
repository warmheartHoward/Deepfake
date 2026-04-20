"""Test Level 2: Face detection on a single image.

Run: python scripts/test_face_detect.py --image path/to/face.jpg
Expected: Face detected, annotated image saved to outputs/test_detection.jpg
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import argparse
import cv2
import numpy as np
from pathlib import Path
from rich.console import Console

console = Console()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", "-i", required=True, help="Input image path")
    parser.add_argument("--models-dir", default="models", help="Models directory")
    parser.add_argument("--gpu", type=int, default=0, help="GPU device ID")
    args = parser.parse_args()

    console.rule("[bold cyan]DeepFace - Face Detection Test[/bold cyan]")

    from src.face.detector import FaceDetector

    detector = FaceDetector(
        models_dir=args.models_dir,
        det_size=(640, 640),
        det_thresh=0.5,
        gpu_id=args.gpu,
    )

    img = cv2.imread(args.image)
    if img is None:
        console.print(f"[red]Cannot read image: {args.image}[/red]")
        return 1

    console.print(f"Image: {args.image} ({img.shape[1]}x{img.shape[0]})")
    console.print("Detecting faces...")

    faces = detector.detect(img)

    if not faces:
        console.print("[red]✗ No faces detected[/red]")
        return 1

    console.print(f"[green]✓ Detected {len(faces)} face(s)[/green]")

    # Draw annotations
    annotated = img.copy()
    for i, face in enumerate(faces):
        bbox = face.bbox.astype(int)
        score = face.det_score

        # Draw bounding box
        cv2.rectangle(annotated, (bbox[0], bbox[1]), (bbox[2], bbox[3]), (0, 255, 0), 2)
        cv2.putText(annotated, f"#{i} {score:.3f}",
                    (bbox[0], bbox[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        # Draw 5 keypoints
        if hasattr(face, "kps") and face.kps is not None:
            for kp in face.kps:
                cv2.circle(annotated, (int(kp[0]), int(kp[1])), 3, (0, 0, 255), -1)

        console.print(f"  Face #{i}: bbox={bbox}, score={score:.4f}, "
                      f"embedding={'yes' if hasattr(face, 'embedding') and face.embedding is not None else 'no'}")

    # Save annotated image
    out_dir = Path("outputs")
    out_dir.mkdir(exist_ok=True)
    out_path = str(out_dir / "test_detection.jpg")
    cv2.imwrite(out_path, annotated)
    console.print(f"\n[green]✓ Annotated image saved: {out_path}[/green]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
