"""File handling utilities."""
from pathlib import Path
from typing import BinaryIO
import tempfile
import shutil


def ensure_dir(path: Path) -> Path:
    """Ensure directory exists."""
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_uploaded_file(uploaded_file, target_dir: Path) -> Path:
    """Save an uploaded file to disk."""
    ensure_dir(target_dir)
    target_path = target_dir / uploaded_file.name
    
    with open(target_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    
    return target_path


def get_temp_dir() -> Path:
    """Get a temporary directory."""
    return Path(tempfile.mkdtemp())


def cleanup_temp(path: Path):
    """Clean up temporary files."""
    if path.exists():
        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink()
