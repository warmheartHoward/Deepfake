from __future__ import annotations

import hashlib
import os
import urllib.request
from pathlib import Path
from typing import Optional

from rich.console import Console
from rich.progress import BarColumn, DownloadColumn, Progress, TextColumn, TransferSpeedColumn

console = Console()


class ModelManager:
    """Handles model downloading and verification."""

    def __init__(self, models_dir: str | Path):
        self.models_dir = Path(models_dir)

    def ensure_model(self, local_path: str, url: str, sha256: Optional[str] = None) -> Path:
        """Download model if not present. Returns local path."""
        target = self.models_dir / local_path if not Path(local_path).is_absolute() else Path(local_path)
        target.parent.mkdir(parents=True, exist_ok=True)

        if target.exists():
            if sha256 and not self._verify_sha256(target, sha256):
                console.print(f"[yellow]Checksum mismatch for {target.name}, re-downloading...[/yellow]")
                target.unlink()
            else:
                return target

        console.print(f"[cyan]Downloading {target.name}...[/cyan]")
        self._download(url, target)

        if sha256 and not self._verify_sha256(target, sha256):
            raise RuntimeError(f"Downloaded file {target.name} has wrong checksum.")

        console.print(f"[green]✓ {target.name} ready[/green]")
        return target

    def ensure_hf_model(self, repo_id: str, filename: str, local_path: str) -> Path:
        """Download from HuggingFace Hub."""
        try:
            from huggingface_hub import hf_hub_download
        except ImportError:
            raise ImportError("huggingface_hub not installed. Run: pip install huggingface_hub")

        target = self.models_dir / local_path if not Path(local_path).is_absolute() else Path(local_path)
        if target.exists():
            return target

        target.parent.mkdir(parents=True, exist_ok=True)
        console.print(f"[cyan]Downloading {filename} from HuggingFace ({repo_id})...[/cyan]")

        cached = hf_hub_download(repo_id=repo_id, filename=filename)
        import shutil
        shutil.copy2(cached, target)
        console.print(f"[green]✓ {target.name} ready[/green]")
        return target

    def _download(self, url: str, target: Path) -> None:
        with Progress(
            TextColumn("[bold blue]{task.fields[filename]}"),
            BarColumn(),
            DownloadColumn(),
            TransferSpeedColumn(),
        ) as progress:
            task = progress.add_task("download", filename=target.name, total=None)

            def reporthook(block_num, block_size, total_size):
                if total_size > 0:
                    progress.update(task, total=total_size, completed=block_num * block_size)

            urllib.request.urlretrieve(url, target, reporthook=reporthook)

    def _verify_sha256(self, path: Path, expected: str) -> bool:
        sha = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(8192), b""):
                sha.update(chunk)
        return sha.hexdigest() == expected
