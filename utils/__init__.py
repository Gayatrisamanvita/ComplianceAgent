"""Utilities Package"""
from .file_handlers import save_uploaded_file, ensure_dir
from .validators import validate_file_type

# SAM Segmenter - lazy import to avoid loading heavy dependencies
def get_sam_segmenter():
    from .sam_segmenter import SAMSegmenter
    return SAMSegmenter

# Grounded SAM - lazy import
def get_grounded_sam():
    from .grounded_sam import GroundedSAM
    return GroundedSAM

__all__ = ["save_uploaded_file", "ensure_dir", "validate_file_type", "get_sam_segmenter", "get_grounded_sam"]

