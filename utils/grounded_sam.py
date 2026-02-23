"""
Grounded SAM - Text-based multi-defect detection and segmentation.
Combines Grounding DINO (text-to-box) + SAM (box-to-mask) for precise defect detection.
"""
import io
import logging
from pathlib import Path
from typing import List, Optional, Tuple, Dict, Any
from dataclasses import dataclass

import numpy as np

logger = logging.getLogger(__name__)

# Model checkpoint paths
CHECKPOINT_DIR = Path(__file__).parent.parent / "models"
GROUNDING_DINO_CONFIG = "GroundingDINO_SwinT_OGC.py"
GROUNDING_DINO_CHECKPOINT = "groundingdino_swint_ogc.pth"

# Default detection prompt for aviation defects
DEFAULT_DEFECT_PROMPT = "crack . corrosion . rust . damage . dent . scratch . wear . deterioration"


@dataclass
class DefectResult:
    """Result of a detected defect."""
    label: str
    confidence: float
    box: Tuple[int, int, int, int]  # x1, y1, x2, y2
    mask: Optional[np.ndarray] = None
    center: Optional[Tuple[int, int]] = None


class GroundedSAM:
    """
    Grounded SAM for text-based multi-defect detection.
    
    Uses Grounding DINO for text-to-bounding-box detection,
    then SAM for precise segmentation within those boxes.
    """
    
    def __init__(
        self,
        box_threshold: float = 0.25,
        text_threshold: float = 0.25,
        device: str = "cpu"
    ):
        """
        Initialize Grounded SAM.
        
        Args:
            box_threshold: Confidence threshold for box detection
            text_threshold: Confidence threshold for text matching
            device: Device to run models on ("cpu" or "cuda")
        """
        self.box_threshold = box_threshold
        self.text_threshold = text_threshold
        self.device = device
        
        self.grounding_dino = None
        self.sam_predictor = None
        self.is_available = False
        
        self._load_models()
    
    def _load_models(self):
        """Load Grounding DINO and SAM models."""
        try:
            # Import dependencies
            from PIL import Image
            import torch
            
            # Try to load Grounding DINO
            try:
                from groundingdino.util.inference import load_model, predict
                from groundingdino.util import box_ops
                self.gd_predict = predict
                self.box_ops = box_ops
                
                # Check for Grounding DINO checkpoint
                config_path = CHECKPOINT_DIR / GROUNDING_DINO_CONFIG
                checkpoint_path = CHECKPOINT_DIR / GROUNDING_DINO_CHECKPOINT
                
                if not checkpoint_path.exists():
                    logger.warning(
                        f"Grounding DINO checkpoint not found at {checkpoint_path}. "
                        f"Download from: https://github.com/IDEA-Research/GroundingDINO/releases"
                    )
                    # Try to use model from HuggingFace instead
                    self._load_from_huggingface()
                    return
                
                logger.info(f"Loading Grounding DINO from {checkpoint_path}")
                self.grounding_dino = load_model(str(config_path), str(checkpoint_path))
                self.grounding_dino.to(self.device)
                
            except ImportError:
                logger.info("Using HuggingFace Grounding DINO model")
                self._load_from_huggingface()
                return
            
            # Load SAM
            try:
                from segment_anything import sam_model_registry, SamPredictor
                
                sam_checkpoint = CHECKPOINT_DIR / "sam_vit_b_01ec64.pth"
                if sam_checkpoint.exists():
                    logger.info(f"Loading SAM from {sam_checkpoint}")
                    sam = sam_model_registry["vit_b"](checkpoint=str(sam_checkpoint))
                    sam.to(device=self.device)
                    self.sam_predictor = SamPredictor(sam)
                else:
                    logger.warning("SAM checkpoint not found, segmentation will be disabled")
                    
            except ImportError:
                logger.warning("SAM not available, only detection will work")
            
            self.is_available = True
            logger.info("Grounded SAM initialized successfully")
            
        except Exception as e:
            logger.error(f"Failed to initialize Grounded SAM: {e}")
            self.is_available = False
    
    def _load_from_huggingface(self):
        """Load Grounding DINO from HuggingFace transformers."""
        try:
            from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
            import torch
            
            model_id = "IDEA-Research/grounding-dino-tiny"
            logger.info(f"Loading Grounding DINO from HuggingFace: {model_id}")
            
            self.processor = AutoProcessor.from_pretrained(model_id)
            
            # Use device_map and torch_dtype to avoid meta tensor issues
            # Don't use .to(device) as it causes "Cannot copy out of meta tensor" error
            try:
                self.grounding_dino = AutoModelForZeroShotObjectDetection.from_pretrained(
                    model_id,
                    device_map=self.device if self.device != "cpu" else None,
                    torch_dtype=torch.float32,
                    low_cpu_mem_usage=False  # Avoid meta tensors
                )
                if self.device == "cpu":
                    self.grounding_dino = self.grounding_dino.to(self.device)
            except Exception as e:
                # Fallback: try without device_map
                logger.warning(f"First attempt failed: {e}, trying fallback...")
                self.grounding_dino = AutoModelForZeroShotObjectDetection.from_pretrained(
                    model_id,
                    torch_dtype=torch.float32
                )
                # Skip .to() call which causes meta tensor issues
            
            self.use_hf_model = True
            
            # Load SAM with PyTorch 2.x compatibility
            try:
                from segment_anything import sam_model_registry, SamPredictor
                sam_checkpoint = CHECKPOINT_DIR / "sam_vit_b_01ec64.pth"
                if sam_checkpoint.exists():
                    # Use weights_only=True for security and compatibility
                    sam = sam_model_registry["vit_b"](checkpoint=str(sam_checkpoint))
                    # Use to_empty() then load for PyTorch 2.x meta tensor compatibility
                    try:
                        sam.to(device=self.device)
                    except RuntimeError as e:
                        if "meta tensor" in str(e):
                            logger.warning("Using to_empty for SAM due to meta tensor issue")
                            sam = sam.to_empty(device=self.device)
                            # Reload weights after to_empty
                            state_dict = torch.load(str(sam_checkpoint), map_location=self.device, weights_only=True)
                            sam.load_state_dict(state_dict, assign=True)
                        else:
                            raise
                    self.sam_predictor = SamPredictor(sam)
            except ImportError:
                logger.warning("SAM not available")
            except Exception as e:
                logger.warning(f"SAM loading failed: {e}")
            
            self.is_available = True
            logger.info("Grounded SAM (HuggingFace) initialized successfully")
            
        except Exception as e:
            logger.error(f"Failed to load from HuggingFace: {e}")
            self.is_available = False
    
    def detect_and_segment(
        self,
        image: Any,
        text_prompt: str = DEFAULT_DEFECT_PROMPT,
        return_annotated: bool = True
    ) -> Tuple[List[DefectResult], Optional[bytes]]:
        """
        Detect and segment defects based on text prompt.
        
        Args:
            image: PIL Image, numpy array, or bytes
            text_prompt: Text describing defects to find (separated by " . ")
            return_annotated: Whether to return annotated image bytes
            
        Returns:
            Tuple of (list of DefectResults, annotated image bytes or None)
        """
        if not self.is_available:
            logger.warning("Grounded SAM not available")
            return [], None
        
        from PIL import Image as PILImage
        import torch
        
        # Convert to PIL Image
        if isinstance(image, bytes):
            pil_image = PILImage.open(io.BytesIO(image)).convert("RGB")
        elif isinstance(image, np.ndarray):
            pil_image = PILImage.fromarray(image).convert("RGB")
        else:
            pil_image = image.convert("RGB")
        
        image_np = np.array(pil_image)
        
        # Detect with Grounding DINO
        boxes, confidences, labels = self._detect(pil_image, text_prompt)
        
        if len(boxes) == 0:
            logger.info("No defects detected")
            return [], None
        
        logger.info(f"Detected {len(boxes)} potential defects: {labels}")
        
        # Segment each detection with SAM
        results = []
        for i, (box, conf, label) in enumerate(zip(boxes, confidences, labels)):
            x1, y1, x2, y2 = [int(v) for v in box]
            center = ((x1 + x2) // 2, (y1 + y2) // 2)
            
            mask = None
            if self.sam_predictor is not None:
                mask = self._segment_box(image_np, box)
            
            results.append(DefectResult(
                label=label,
                confidence=float(conf),
                box=(x1, y1, x2, y2),
                mask=mask,
                center=center
            ))
        
        # Create annotated image
        annotated_bytes = None
        if return_annotated and results:
            annotated_bytes = self._create_annotated_image(pil_image, results)
        
        return results, annotated_bytes
    
    def _detect(
        self, 
        image: Any,
        text_prompt: str
    ) -> Tuple[List, List, List]:
        """Run Grounding DINO detection."""
        import torch
        
        if hasattr(self, 'use_hf_model') and self.use_hf_model:
            # HuggingFace model
            inputs = self.processor(images=image, text=text_prompt, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            with torch.no_grad():
                outputs = self.grounding_dino(**inputs)
            
            results = self.processor.post_process_grounded_object_detection(
                outputs,
                inputs["input_ids"],
                box_threshold=self.box_threshold,
                text_threshold=self.text_threshold,
                target_sizes=[image.size[::-1]]
            )[0]
            
            boxes = results["boxes"].cpu().numpy()
            scores = results["scores"].cpu().numpy()
            labels = results["labels"]
            
            return boxes.tolist(), scores.tolist(), labels
        
        else:
            # Local model
            from groundingdino.util.inference import load_image
            import torchvision.transforms as T
            
            transform = T.Compose([
                T.ToTensor(),
                T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
            ])
            image_tensor = transform(image).unsqueeze(0).to(self.device)
            
            boxes, logits, phrases = self.gd_predict(
                model=self.grounding_dino,
                image=image_tensor,
                caption=text_prompt,
                box_threshold=self.box_threshold,
                text_threshold=self.text_threshold
            )
            
            # Convert to absolute coordinates
            h, w = image.size[::-1]
            boxes = boxes * torch.tensor([w, h, w, h])
            
            return boxes.tolist(), logits.tolist(), phrases
    
    def _segment_box(self, image_np: np.ndarray, box: List[float]) -> Optional[np.ndarray]:
        """Segment within a bounding box using SAM."""
        try:
            self.sam_predictor.set_image(image_np)
            
            box_np = np.array(box)
            
            masks, scores, _ = self.sam_predictor.predict(
                point_coords=None,
                point_labels=None,
                box=box_np[None, :],
                multimask_output=False
            )
            
            return masks[0]
            
        except Exception as e:
            logger.warning(f"SAM segmentation failed: {e}")
            return None
    
    def _create_annotated_image(
        self,
        image: Any,
        results: List[DefectResult]
    ) -> bytes:
        """Create annotated image with colored masks and labels."""
        from PIL import Image as PILImage, ImageDraw, ImageFont
        import cv2
        
        # Convert to RGBA for transparency
        if isinstance(image, bytes):
            img = PILImage.open(io.BytesIO(image)).convert("RGBA")
        else:
            img = image.convert("RGBA")
        
        # Create overlay
        overlay = PILImage.new("RGBA", img.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        
        # Color palette for different defects
        colors = [
            (255, 0, 0, 150),      # Red
            (255, 165, 0, 150),    # Orange
            (255, 255, 0, 150),    # Yellow
            (0, 255, 0, 150),      # Green
            (0, 255, 255, 150),    # Cyan
            (255, 0, 255, 150),    # Magenta
        ]
        
        img_np = np.array(img.convert("RGB"))
        
        for i, result in enumerate(results):
            color = colors[i % len(colors)]
            box_color = (color[0], color[1], color[2], 255)
            
            x1, y1, x2, y2 = result.box
            
            # Draw mask if available
            if result.mask is not None:
                # Create mask overlay
                mask = result.mask.astype(np.uint8) * 255
                mask_pil = PILImage.fromarray(mask).convert("L")
                mask_overlay = PILImage.new("RGBA", img.size, color)
                overlay = PILImage.composite(mask_overlay, overlay, mask_pil)
                
                # Draw contour
                contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                for contour in contours:
                    points = [(int(p[0][0]), int(p[0][1])) for p in contour]
                    if len(points) >= 3:
                        draw = ImageDraw.Draw(overlay)
                        draw.line(points + [points[0]], fill=box_color, width=3)
            else:
                # Just draw bounding box
                draw.rectangle([x1, y1, x2, y2], outline=box_color, width=3)
            
            # Draw label
            label = f"{result.label} ({result.confidence:.0%})"
            text_bbox = draw.textbbox((0, 0), label)
            text_w = text_bbox[2] - text_bbox[0]
            text_h = text_bbox[3] - text_bbox[1]
            
            # Label background
            draw.rectangle(
                [x1, y1 - text_h - 6, x1 + text_w + 8, y1],
                fill=(0, 0, 0, 200)
            )
            draw.text((x1 + 4, y1 - text_h - 4), label, fill=box_color)
        
        # Composite
        result_img = PILImage.alpha_composite(img, overlay)
        
        # Save to bytes
        output = io.BytesIO()
        result_img.save(output, format="PNG")
        output.seek(0)
        return output.getvalue()


def download_grounding_dino_checkpoint():
    """Download Grounding DINO checkpoint."""
    import urllib.request
    
    url = "https://github.com/IDEA-Research/GroundingDINO/releases/download/v0.1.0-alpha/groundingdino_swint_ogc.pth"
    target_path = CHECKPOINT_DIR / GROUNDING_DINO_CHECKPOINT
    
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    
    if target_path.exists():
        logger.info(f"Checkpoint already exists: {target_path}")
        return target_path
    
    logger.info(f"Downloading Grounding DINO checkpoint...")
    urllib.request.urlretrieve(url, target_path)
    logger.info(f"Downloaded to: {target_path}")
    
    return target_path
