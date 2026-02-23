"""Validation utilities."""
from pathlib import Path
from typing import List


ALLOWED_EXTENSIONS = [".pdf", ".csv"]


def validate_file_type(filename: str) -> bool:
    """Check if file type is supported."""
    suffix = Path(filename).suffix.lower()
    return suffix in ALLOWED_EXTENSIONS


def validate_files(files: List) -> List[str]:
    """Validate a list of files, return list of errors."""
    errors = []
    for f in files:
        if not validate_file_type(f.name):
            errors.append(f"Unsupported file type: {f.name}")
    return errors
