"""Test Level 0: Verify GPU environment setup.

Run: python scripts/test_gpu.py
Expected: PyTorch CUDA available, CUDAExecutionProvider in onnxruntime
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from rich.console import Console
from rich.table import Table

console = Console()


def main():
    console.rule("[bold cyan]DeepFace - GPU Environment Check[/bold cyan]")

    results = []

    # 1. PyTorch
    try:
        import torch
        cuda_ok = torch.cuda.is_available()
        gpu_name = torch.cuda.get_device_name(0) if cuda_ok else "N/A"
        vram = torch.cuda.get_device_properties(0).total_memory // (1024**2) if cuda_ok else 0
        results.append(("PyTorch", torch.__version__, "✓" if cuda_ok else "✗ (no CUDA)",
                        f"{gpu_name}, {vram}MB VRAM" if cuda_ok else "CPU only"))
    except ImportError:
        results.append(("PyTorch", "NOT INSTALLED", "✗", "Run: pip install torch"))

    # 2. ONNX Runtime
    try:
        import onnxruntime as ort
        providers = ort.get_available_providers()
        cuda_provider = "CUDAExecutionProvider" in providers
        results.append(("ONNXRuntime", ort.__version__,
                        "✓" if cuda_provider else "✗ (no CUDA EP)",
                        str(providers)))
    except ImportError:
        results.append(("ONNXRuntime", "NOT INSTALLED", "✗", "Run: pip install onnxruntime-gpu==1.18.1"))

    # 3. InsightFace
    try:
        import insightface
        results.append(("InsightFace", insightface.__version__, "✓", "buffalo_l detection ready"))
    except ImportError:
        results.append(("InsightFace", "NOT INSTALLED", "✗", "Run: pip install insightface==0.7.3"))

    # 4. OpenCV
    try:
        import cv2
        results.append(("OpenCV", cv2.__version__, "✓", ""))
    except ImportError:
        results.append(("OpenCV", "NOT INSTALLED", "✗", "Run: pip install opencv-python"))

    # 5. ffmpeg binary
    import subprocess
    r = subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True)
    if r.returncode == 0:
        ver = r.stdout.split("ffmpeg version ")[1].split(" ")[0] if "ffmpeg version" in r.stdout else "found"
        results.append(("ffmpeg", ver, "✓", "binary available"))
    else:
        results.append(("ffmpeg", "NOT FOUND", "✗", "Install ffmpeg and add to PATH"))

    # Print table
    table = Table(title="Environment Status", show_header=True, header_style="bold magenta")
    table.add_column("Component", style="cyan", no_wrap=True)
    table.add_column("Version", style="white")
    table.add_column("Status", style="bold")
    table.add_column("Notes", style="dim")

    for name, ver, status, notes in results:
        style = "green" if "✓" in status else "red"
        table.add_row(name, ver, f"[{style}]{status}[/{style}]", notes)

    console.print(table)

    # Summary
    all_ok = all("✓" in r[2] for r in results)
    if all_ok:
        console.print("\n[bold green]✓ Environment ready! All components installed.[/bold green]")
    else:
        console.print("\n[bold yellow]⚠ Some components missing. Install them before running the pipeline.[/bold yellow]")

    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
