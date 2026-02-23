"""
SAM Segmenter - Segment Anything Model wrapper for defect segmentation.
Uses point prompts from VLM to segment exact defect regions.
"""
import io
import logging
import os
from pathlib import Path
from typing import List, Optional, Tuple, Union

import numpy as np

# PIL is always needed
try:
    from PIL import Image, ImageDraw
    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False

# SAM will be lazily imported to avoid torch issues at module load
SAM_AVAILABLE = None  # Will be set on first use

logger = logging.getLogger(__name__)

logger = logging.getLogger(__name__)

# Default checkpoint paths
CHECKPOINT_DIR = Path(__file__).parent.parent / "models"
DEFAULT_CHECKPOINT = CHECKPOINT_DIR / "sam_vit_b_01ec64.pth"

# Severity to color mapping (RGBA)
SEVERITY_COLORS = {
    "CRITICAL": (255, 50, 50, 180),    # Red
    "HIGH": (255, 140, 0, 180),         # Orange
    "MEDIUM": (255, 220, 0, 180),       # Yellow
    "LOW": (50, 200, 50, 180),          # Green
}


class SAMSegmenter:
    """Segment Anything Model wrapper for defect segmentation."""
    
    def __init__(
        self, 
        model_type: str = "vit_b",
        checkpoint_path: Optional[str] = None,
        device: str = "cpu"
    ):
        """
        Initialize SAM segmenter.
        
        Args:
            model_type: SAM model type ("vit_b", "vit_l", "vit_h")
            checkpoint_path: Path to SAM checkpoint file
            device: Device to run model on ("cpu" or "cuda")
        """
        global SAM_AVAILABLE
        
        self.model_type = model_type
        self.device = device
        self.predictor = None
        self.is_available = False
        self.sam_model_registry = None
        self.cv2 = None
        
        if not PIL_AVAILABLE:
            logger.warning("PIL not available. SAM segmenter unavailable.")
            return
        
        # Lazy import SAM to avoid torch issues at module load
        if SAM_AVAILABLE is None:
            try:
                import cv2
                from segment_anything import sam_model_registry, SamPredictor
                self.cv2 = cv2
                self.sam_model_registry = sam_model_registry
                self.SamPredictor = SamPredictor
                SAM_AVAILABLE = True
                logger.info("SAM dependencies loaded successfully")
            except ImportError as e:
                SAM_AVAILABLE = False
                logger.warning(f"SAM dependencies not available: {e}")
            except Exception as e:
                SAM_AVAILABLE = False
                logger.warning(f"Error loading SAM: {e}")
        
        if not SAM_AVAILABLE:
            logger.warning("SAM dependencies not installed. Segmentation unavailable.")
            return
        
        # Re-import if needed (for subsequent instances)
        if self.sam_model_registry is None:
            try:
                import cv2
                from segment_anything import sam_model_registry, SamPredictor
                self.cv2 = cv2
                self.sam_model_registry = sam_model_registry
                self.SamPredictor = SamPredictor
            except Exception:
                return
        
        # Determine checkpoint path
        if checkpoint_path:
            self.checkpoint_path = Path(checkpoint_path)
        else:
            self.checkpoint_path = DEFAULT_CHECKPOINT
        
        # Check if checkpoint exists
        if not self.checkpoint_path.exists():
            logger.warning(
                f"SAM checkpoint not found at {self.checkpoint_path}. "
                "Download from: https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth"
            )
            return
        
        try:
            logger.info(f"Loading SAM model ({model_type}) from {self.checkpoint_path}")
            sam = self.sam_model_registry[model_type](checkpoint=str(self.checkpoint_path))
            sam.to(device=device)
            self.predictor = self.SamPredictor(sam)
            self.is_available = True
            logger.info("SAM segmenter initialized successfully")
        except Exception as e:
            logger.error(f"Failed to initialize SAM: {e}")
            self.predictor = None
    
    def segment_from_points(
        self, 
        image: Union[bytes, np.ndarray, Image.Image],
        points: List[Tuple[float, float]],
        point_labels: Optional[List[int]] = None
    ) -> Optional[np.ndarray]:
        """
        Segment regions containing the given points.
        
        Args:
            image: Input image (bytes, numpy array, or PIL Image)
            points: List of (x%, y%) tuples as percentages of image dimensions
            point_labels: List of labels (1=foreground, 0=background). Default all foreground.
            
        Returns:
            Binary mask of segmented region(s), or None if failed
        """
        if not self.is_available:
            logger.warning("SAM not available for segmentation")
            return None
        
        if not points:
            return None
        
        try:
            # Convert image to numpy array
            if isinstance(image, bytes):
                img = Image.open(io.BytesIO(image))
                image_np = np.array(img.convert("RGB"))
            elif isinstance(image, Image.Image):
                image_np = np.array(image.convert("RGB"))
            else:
                image_np = image
            
            h, w = image_np.shape[:2]
            
            # Convert percentage points to pixel coordinates
            point_coords = np.array([
                [int(x * w / 100), int(y * h / 100)] 
                for x, y in points
            ])
            
            # Default all points to foreground
            if point_labels is None:
                point_labels = [1] * len(points)
            point_labels = np.array(point_labels)
            
            # Set image and predict
            self.predictor.set_image(image_np)
            
            masks, scores, _ = self.predictor.predict(
                point_coords=point_coords,
                point_labels=point_labels,
                multimask_output=True
            )
            
            # Return the mask with highest score
            best_mask_idx = np.argmax(scores)
            return masks[best_mask_idx]
            
        except Exception as e:
            logger.error(f"Segmentation failed: {e}")
            return None
    
    def create_annotated_image(
        self,
        image: Union[bytes, np.ndarray, Image.Image],
        mask: np.ndarray,
        severity: str = "MEDIUM",
        outline_width: int = 3,
        fill_opacity: float = 0.3
    ) -> bytes:
        """
        Create an annotated image with the segmentation mask overlaid.
        
        Args:
            image: Original image
            mask: Binary segmentation mask
            severity: Severity level for color selection
            outline_width: Width of the outline in pixels
            fill_opacity: Opacity of fill (0-1)
            
        Returns:
            Annotated image as bytes (PNG format)
        """
        # Convert image to PIL
        if isinstance(image, bytes):
            img = Image.open(io.BytesIO(image)).convert("RGBA")
        elif isinstance(image, np.ndarray):
            img = Image.fromarray(image).convert("RGBA")
        else:
            img = image.convert("RGBA")
        
        # Get color for severity
        color = SEVERITY_COLORS.get(severity, SEVERITY_COLORS["MEDIUM"])
        
        # Create overlay for fill
        overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
        overlay_draw = ImageDraw.Draw(overlay)
        
        # Convert mask to contours for outline
        mask_uint8 = (mask * 255).astype(np.uint8)
        contours, _ = self.cv2.findContours(mask_uint8, self.cv2.RETR_EXTERNAL, self.cv2.CHAIN_APPROX_SIMPLE)
        
        # Draw filled region with transparency
        fill_color = (color[0], color[1], color[2], int(255 * fill_opacity))
        for contour in contours:
            points = [(int(p[0][0]), int(p[0][1])) for p in contour]
            if len(points) >= 3:
                overlay_draw.polygon(points, fill=fill_color)
        
        # Draw outline
        outline_color = (color[0], color[1], color[2], 255)
        for contour in contours:
            points = [(int(p[0][0]), int(p[0][1])) for p in contour]
            if len(points) >= 3:
                # Draw thicker outline
                for i in range(outline_width):
                    overlay_draw.line(points + [points[0]], fill=outline_color, width=1)
        
        # Composite
        result = Image.alpha_composite(img, overlay)
        
        # Convert back to bytes
        output = io.BytesIO()
        result.save(output, format="PNG")
        output.seek(0)
        return output.getvalue()
    
    def segment_and_annotate(
        self,
        image: Union[bytes, np.ndarray, Image.Image],
        points: List[Tuple[float, float]],
        severity: str = "MEDIUM",
        add_label: bool = True,
        label_text: Optional[str] = None
    ) -> Tuple[Optional[bytes], Optional[np.ndarray]]:
        """
        Segment defect region and create annotated image in one step.
        
        Args:
            image: Input image
            points: List of (x%, y%) defect point coordinates
            severity: Severity level
            add_label: Whether to add text label
            label_text: Custom label text (default: severity)
            
        Returns:
            Tuple of (annotated_image_bytes, mask)
        """
        mask = self.segment_from_points(image, points)
        
        if mask is None:
            # If SAM fails, create simple circle annotations
            return self._fallback_annotation(image, points, severity, label_text), None
        
        annotated = self.create_annotated_image(image, mask, severity)
        
        if add_label and label_text:
            annotated = self._add_label(annotated, label_text, severity)
        
        return annotated, mask
    
    def _fallback_annotation(
        self,
        image: Union[bytes, np.ndarray, Image.Image],
        points: List[Tuple[float, float]],
        severity: str,
        label_text: Optional[str] = None
    ) -> bytes:
        """
        Create simple circle annotations when SAM is unavailable.
        """
        if isinstance(image, bytes):
            img = Image.open(io.BytesIO(image)).convert("RGBA")
        elif isinstance(image, np.ndarray):
            img = Image.fromarray(image).convert("RGBA")
        else:
            img = image.convert("RGBA")
        
        draw = ImageDraw.Draw(img)
        w, h = img.size
        
        color = SEVERITY_COLORS.get(severity, SEVERITY_COLORS["MEDIUM"])[:3]
        
        for x_pct, y_pct in points:
            x = int(x_pct * w / 100)
            y = int(y_pct * h / 100)
            radius = min(w, h) // 10
            
            # Draw circle
            draw.ellipse(
                [(x - radius, y - radius), (x + radius, y + radius)],
                outline=color,
                width=3
            )
        
        if label_text:
            img = self._add_label_to_image(img, label_text, severity)
        
        output = io.BytesIO()
        img.save(output, format="PNG")
        output.seek(0)
        return output.getvalue()
    
    def _add_label(self, image_bytes: bytes, text: str, severity: str) -> bytes:
        """Add a text label to the image."""
        img = Image.open(io.BytesIO(image_bytes)).convert("RGBA")
        return self._add_label_to_image(img, text, severity)
    
    def _add_label_to_image(self, img: Image.Image, text: str, severity: str) -> bytes:
        """Add text label to PIL Image and return bytes."""
        draw = ImageDraw.Draw(img)
        color = SEVERITY_COLORS.get(severity, SEVERITY_COLORS["MEDIUM"])[:3]
        
        # Add text at top-left
        text_bbox = draw.textbbox((0, 0), text)
        text_w = text_bbox[2] - text_bbox[0]
        text_h = text_bbox[3] - text_bbox[1]
        
        # Draw background rectangle
        padding = 5
        draw.rectangle(
            [(5, 5), (text_w + 15, text_h + 15)],
            fill=(0, 0, 0, 180)
        )
        
        # Draw text
        draw.text((10, 8), text, fill=color)
        
        output = io.BytesIO()
        img.save(output, format="PNG")
        output.seek(0)
        return output.getvalue()


def download_sam_checkpoint(model_type: str = "vit_b", target_dir: Optional[Path] = None) -> Path:
    """
    Download SAM checkpoint if not present.
    
    Args:
        model_type: Model type to download
        target_dir: Directory to save checkpoint
        
    Returns:
        Path to checkpoint file
    """
    import urllib.request
    
    checkpoints = {
        "vit_h": "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth",
        "vit_l": "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_l_0b3195.pth",
        "vit_b": "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth",
    }
    
    if model_type not in checkpoints:
        raise ValueError(f"Unknown model type: {model_type}")
    
    url = checkpoints[model_type]
    filename = url.split("/")[-1]
    
    if target_dir is None:
        target_dir = CHECKPOINT_DIR
    
    target_dir.mkdir(parents=True, exist_ok=True)
    target_path = target_dir / filename
    
    if target_path.exists():
        logger.info(f"Checkpoint already exists: {target_path}")
        return target_path
    
    logger.info(f"Downloading SAM checkpoint ({model_type})...")
    urllib.request.urlretrieve(url, target_path)
    logger.info(f"Downloaded to: {target_path}")
    
    return target_path
