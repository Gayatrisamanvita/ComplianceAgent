"""
Input Parser Agent - Handles PDF and CSV file parsing with VLM support.
"""
import fitz  # PyMuPDF
import pdfplumber
import pandas as pd
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from dataclasses import dataclass, field
import io
import re
import logging

from .base_agent import BaseAgent

# Try to import VLM analyzer
try:
    from .vlm_analyzer import VLMAnalyzer, ImageAnalysisResult
    VLM_AVAILABLE = True
except ImportError:
    VLM_AVAILABLE = False
    VLMAnalyzer = None

# Try to import SAM segmenter
try:
    from utils.sam_segmenter import SAMSegmenter
    SAM_AVAILABLE = True
except ImportError:
    SAM_AVAILABLE = False
    SAMSegmenter = None

# Try to import Grounded SAM
try:
    from utils.grounded_sam import GroundedSAM
    GROUNDED_SAM_AVAILABLE = True
except ImportError:
    GROUNDED_SAM_AVAILABLE = False
    GroundedSAM = None

logger = logging.getLogger(__name__)


@dataclass
class TextBlock:
    """Represents a block of text with its position in the document."""
    text: str
    page_num: int
    bbox: Tuple[float, float, float, float]  # x0, y0, x1, y1
    block_type: str = "text"  # text, table, header


@dataclass
class ImageBlock:
    """Represents an extracted image from the document."""
    bytes: bytes
    page_num: int
    bbox: Tuple[float, float, float, float]
    image_type: str  # png, jpeg, etc.
    width: int
    height: int
    description: str = ""  # VLM-generated description
    analysis: Optional[Any] = None  # VLM analysis result
    annotated_bytes: Optional[bytes] = None  # Image with SAM-marked defects
    xref: Optional[int] = None  # PDF image reference for matching
    source_file: str = ""  # Source filename for filtering


@dataclass
class ParsedDocument:
    """Represents a parsed document with extracted content."""
    filename: str
    file_type: str
    content: str
    text_blocks: List[TextBlock] = field(default_factory=list)
    tables: List[pd.DataFrame] = field(default_factory=list)
    images: List[ImageBlock] = field(default_factory=list)  # Extracted images
    metadata: Dict[str, Any] = field(default_factory=dict)
    raw_bytes: bytes = field(default=b"", repr=False)


class InputParserAgent(BaseAgent):
    """Agent responsible for parsing PDF and CSV files with VLM support."""
    
    def __init__(self, enable_vlm: bool = True, enable_sam: bool = True, **kwargs):
        super().__init__(**kwargs)
        self.supported_extensions = [".pdf", ".csv"]
        
        # Initialize VLM for image analysis
        self.vlm = None
        if enable_vlm and VLM_AVAILABLE:
            try:
                self.vlm = VLMAnalyzer()
                if not self.vlm.is_available:
                    self.vlm = None
                    logger.warning("VLM not available - image analysis disabled")
                else:
                    logger.info("VLM initialized for image analysis")
            except Exception as e:
                logger.warning(f"Failed to initialize VLM: {e}")
                self.vlm = None
        
        # Initialize SAM for defect segmentation
        self.sam = None
        if enable_sam and SAM_AVAILABLE and self.vlm is not None:
            try:
                self.sam = SAMSegmenter(model_type="vit_b")
                if not self.sam.is_available:
                    self.sam = None
                    logger.warning("SAM not available - defect segmentation disabled")
                else:
                    logger.info("SAM initialized for defect segmentation")
            except Exception as e:
                logger.warning(f"Failed to initialize SAM: {e}")
                self.sam = None
        
        # Initialize Grounded SAM for text-based multi-defect detection
        self.grounded_sam = None
        try:
            import config
            use_grounded_sam = getattr(config, 'USE_GROUNDED_SAM', False)
        except ImportError:
            use_grounded_sam = False
        
        if use_grounded_sam and GROUNDED_SAM_AVAILABLE:
            try:
                import config
                self.grounded_sam = GroundedSAM(
                    box_threshold=getattr(config, 'GROUNDED_SAM_BOX_THRESHOLD', 0.25),
                    text_threshold=getattr(config, 'GROUNDED_SAM_TEXT_THRESHOLD', 0.25)
                )
                if not self.grounded_sam.is_available:
                    self.grounded_sam = None
                    logger.warning("Grounded SAM not available - falling back to VLM+SAM")
                else:
                    logger.info("Grounded SAM initialized for multi-defect detection")
            except Exception as e:
                logger.warning(f"Failed to initialize Grounded SAM: {e}")
                self.grounded_sam = None
    
    def process(self, data: Any) -> Dict[str, Any]:
        """
        Process uploaded files and extract content.
        
        Args:
            data: Can be a file path (str/Path), bytes with filename, or list of these
            
        Returns:
            Dictionary containing parsed documents and metadata
        """
        if isinstance(data, (str, Path)):
            documents = [self._parse_file(Path(data))]
        elif isinstance(data, list):
            documents = [self._parse_file(Path(f)) if isinstance(f, (str, Path)) 
                        else self._parse_uploaded_file(f) for f in data]
        elif isinstance(data, dict) and "bytes" in data:
            documents = [self._parse_uploaded_file(data)]
        else:
            raise ValueError(f"Unsupported input type: {type(data)}")
        
        # Combine all content for analysis
        combined_content = "\n\n".join([doc.content for doc in documents])
        
        return {
            "documents": documents,
            "combined_content": combined_content,
            "file_count": len(documents),
            "total_tables": sum(len(doc.tables) for doc in documents)
        }
    
    def _parse_file(self, file_path: Path) -> ParsedDocument:
        """Parse a file from disk."""
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
        
        suffix = file_path.suffix.lower()
        if suffix not in self.supported_extensions:
            raise ValueError(f"Unsupported file type: {suffix}")
        
        with open(file_path, "rb") as f:
            file_bytes = f.read()
        
        if suffix == ".pdf":
            return self._parse_pdf(file_bytes, file_path.name)
        elif suffix == ".csv":
            return self._parse_csv(file_bytes, file_path.name)
    
    def _parse_uploaded_file(self, file_data: Dict[str, Any]) -> ParsedDocument:
        """Parse an uploaded file (from Streamlit file_uploader)."""
        filename = file_data.get("name", "unknown")
        file_bytes = file_data.get("bytes", b"")
        
        suffix = Path(filename).suffix.lower()
        
        if suffix == ".pdf":
            return self._parse_pdf(file_bytes, filename)
        elif suffix == ".csv":
            return self._parse_csv(file_bytes, filename)
        else:
            raise ValueError(f"Unsupported file type: {suffix}")
    
    def _parse_pdf(self, file_bytes: bytes, filename: str) -> ParsedDocument:
        """Parse a PDF file and extract text, tables, and images with positions."""
        text_blocks = []
        tables = []
        images = []
        full_text = []
        metadata = {}
        
        # Use PyMuPDF for text and image extraction
        doc = fitz.open(stream=file_bytes, filetype="pdf")
        metadata = {
            "page_count": len(doc),
            "title": doc.metadata.get("title", ""),
            "author": doc.metadata.get("author", ""),
            "creation_date": doc.metadata.get("creationDate", "")
        }
        
        for page_num, page in enumerate(doc):
            # Extract text blocks with positions
            blocks = page.get_text("dict")["blocks"]
            
            for block in blocks:
                if "lines" in block:
                    block_text = ""
                    for line in block["lines"]:
                        for span in line["spans"]:
                            block_text += span["text"] + " "
                    
                    if block_text.strip():
                        text_blocks.append(TextBlock(
                            text=block_text.strip(),
                            page_num=page_num + 1,
                            bbox=tuple(block["bbox"]),
                            block_type="text"
                        ))
                        full_text.append(block_text.strip())
            
            # Extract images from page with actual positions
            image_list = page.get_images()
            image_info_list = page.get_image_info(xrefs=True)
            
            for img_index, img in enumerate(image_list):
                try:
                    xref = img[0]
                    base_image = doc.extract_image(xref)
                    image_bytes = base_image["image"]
                    image_ext = base_image["ext"]
                    width = base_image.get("width", 0)
                    height = base_image.get("height", 0)
                    
                    # Skip very small images (likely icons/decorations)
                    if width < 50 or height < 50:
                        continue
                    
                    # Get actual bbox from image info
                    actual_bbox = (0, 0, width, height)  # Default
                    for info in image_info_list:
                        if info.get('xref') == xref:
                            actual_bbox = info.get('bbox', actual_bbox)
                            break
                    
                    # Analyze image with VLM if available
                    description = ""
                    analysis = None
                    annotated_bytes = None
                    
                    # Method 1: Grounded SAM (text-based multi-defect detection)
                    if self.grounded_sam and self.grounded_sam.is_available:
                        try:
                            import config
                            defect_prompt = getattr(config, 'DEFECT_DETECTION_PROMPT', 
                                "crack . corrosion . rust . damage . dent . scratch")
                            
                            results, annotated_bytes = self.grounded_sam.detect_and_segment(
                                image_bytes, 
                                text_prompt=defect_prompt
                            )
                            
                            if results:
                                # Create analysis result from Grounded SAM output
                                detected_issues = [f"{r.label} ({r.confidence:.0%})" for r in results]
                                max_conf = max(r.confidence for r in results)
                                
                                # Determine severity based on detection confidence and count
                                if len(results) >= 3 or max_conf > 0.8:
                                    severity = "CRITICAL"
                                elif len(results) >= 2 or max_conf > 0.6:
                                    severity = "HIGH"
                                elif max_conf > 0.4:
                                    severity = "MEDIUM"
                                else:
                                    severity = "LOW"
                                
                                description = f"Detected {len(results)} defect(s): {', '.join(r.label for r in results)}"
                                
                                # Create analysis object compatible with existing pipeline
                                analysis = type('GroundedSAMResult', (), {
                                    'description': description,
                                    'detected_issues': detected_issues,
                                    'severity': severity,
                                    'confidence': max_conf,
                                    'analysis_type': 'grounded_sam',
                                    'raw_response': str([r.label for r in results]),
                                    'defect_points': [(r.center[0] * 100 / width, r.center[1] * 100 / height) 
                                                      for r in results if r.center]
                                })()
                                
                                logger.info(f"Grounded SAM detected {len(results)} defects on page {page_num + 1}")
                            else:
                                logger.info(f"Grounded SAM found no defects on page {page_num + 1}")
                                
                        except Exception as e:
                            logger.warning(f"Grounded SAM failed: {e}, falling back to VLM+SAM")
                    
                    # Method 2: VLM + SAM (fallback)
                    if analysis is None and self.vlm and self.vlm.is_available:
                        try:
                            # Determine analysis type based on document context
                            analysis = self.vlm.analyze_image(
                                image_bytes, 
                                analysis_type="aviation" if self._is_aviation_context(full_text) else "general"
                            )
                            if analysis:
                                description = analysis.description
                                severity = getattr(analysis, 'severity', 'NONE')
                                defect_points = getattr(analysis, 'defect_points', [])
                                
                                # Check if we should annotate this image
                                should_annotate = (
                                    severity not in ['NONE', 'LOW', ''] or
                                    getattr(analysis, 'detected_issues', []) or
                                    any(kw in description.lower() for kw in 
                                        ['crack', 'corrosion', 'damage', 'defect', 'deterioration'])
                                )
                                
                                if should_annotate and annotated_bytes is None:
                                    # If no defect points, use center of image as fallback
                                    if not defect_points:
                                        defect_points = [(50, 50)]  # Center point
                                        logger.info(f"No defect_points from VLM, using center fallback")
                                    
                                    # Try SAM first, fall back to simple circles
                                    if self.sam and self.sam.is_available:
                                        try:
                                            label = f"{severity}: {description[:30]}"
                                            annotated_bytes, _ = self.sam.segment_and_annotate(
                                                image_bytes,
                                                defect_points,
                                                severity=severity,
                                                add_label=True,
                                                label_text=label
                                            )
                                            logger.info(f"SAM segmented defect in image on page {page_num + 1}")
                                        except Exception as sam_err:
                                            logger.warning(f"SAM segmentation failed: {sam_err}")
                                            annotated_bytes = self._create_simple_annotation(
                                                image_bytes, defect_points, severity, description
                                            )
                                    else:
                                        # No SAM available, use simple annotation
                                        annotated_bytes = self._create_simple_annotation(
                                            image_bytes, defect_points, severity, description
                                        )
                                        logger.info(f"Created simple annotation for image on page {page_num + 1}")
                                            
                        except Exception as e:
                            logger.warning(f"VLM analysis failed for image: {e}")
                    
                    image_block = ImageBlock(
                        bytes=image_bytes,
                        page_num=page_num + 1,
                        bbox=actual_bbox,
                        image_type=image_ext,
                        width=width,
                        height=height,
                        description=description,
                        analysis=analysis,
                        annotated_bytes=annotated_bytes,
                        xref=xref,
                        source_file=filename  # Track source file
                    )
                    images.append(image_block)
                    
                    # Add image description to content if available
                    if description:
                        full_text.append(f"\n[IMAGE on page {page_num + 1}]: {description}")
                    else:
                        full_text.append(f"\n[IMAGE on page {page_num + 1}]: {width}x{height} {image_ext} image")
                        
                except Exception as e:
                    logger.warning(f"Failed to extract image: {e}")
        
        doc.close()
        
        # Use pdfplumber for table extraction
        try:
            with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
                for page_num, page in enumerate(pdf.pages):
                    page_tables = page.extract_tables()
                    for table in page_tables:
                        if table and len(table) > 1:
                            # Convert to DataFrame
                            df = pd.DataFrame(table[1:], columns=table[0])
                            tables.append(df)
                            
                            # Add table content to full text
                            full_text.append(f"\n[TABLE on page {page_num + 1}]\n{df.to_string()}")
        except Exception as e:
            self.log(f"Table extraction warning: {e}", "warning")
        
        # Update metadata with image info
        metadata["image_count"] = len(images)
        metadata["vlm_enabled"] = self.vlm is not None and self.vlm.is_available
        
        return ParsedDocument(
            filename=filename,
            file_type="pdf",
            content="\n\n".join(full_text),
            text_blocks=text_blocks,
            tables=tables,
            images=images,
            metadata=metadata,
            raw_bytes=file_bytes
        )
    
    def _is_aviation_context(self, text_parts: List[str]) -> bool:
        """Check if document content suggests aviation context."""
        aviation_keywords = [
            "aircraft", "aviation", "airworthiness", "faa", "dgca", "easa", "caa",
            "wing", "fuselage", "engine", "propeller", "landing gear", "inspection",
            "maintenance", "airline", "flight", "pilot", "airframe"
        ]
        combined_text = " ".join(text_parts).lower()
        return any(kw in combined_text for kw in aviation_keywords)
    
    def _parse_csv(self, file_bytes: bytes, filename: str) -> ParsedDocument:
        """Parse a CSV file."""
        try:
            # Try different encodings
            for encoding in ["utf-8", "latin-1", "cp1252"]:
                try:
                    df = pd.read_csv(io.BytesIO(file_bytes), encoding=encoding)
                    break
                except UnicodeDecodeError:
                    continue
            else:
                raise ValueError("Could not decode CSV file")
            
            # Clean column names
            df.columns = [str(col).strip() for col in df.columns]
            
            # Create text content from CSV
            content_parts = [
                f"CSV File: {filename}",
                f"Columns: {', '.join(df.columns)}",
                f"Rows: {len(df)}",
                "",
                "Data Preview:",
                df.head(20).to_string(),
                "",
                "Full Data:",
                df.to_string()
            ]
            
            # Create text blocks for each row
            text_blocks = []
            for idx, row in df.iterrows():
                row_text = " | ".join([f"{col}: {val}" for col, val in row.items()])
                text_blocks.append(TextBlock(
                    text=row_text,
                    page_num=1,
                    bbox=(0, idx * 20, 500, (idx + 1) * 20),
                    block_type="table_row"
                ))
            
            return ParsedDocument(
                filename=filename,
                file_type="csv",
                content="\n".join(content_parts),
                text_blocks=text_blocks,
                tables=[df],
                metadata={
                    "columns": list(df.columns),
                    "row_count": len(df),
                    "column_count": len(df.columns)
                },
                raw_bytes=file_bytes
            )
            
        except Exception as e:
            self.log(f"Error parsing CSV: {e}", "error")
            raise
    
    def _create_simple_annotation(
        self, 
        image_bytes: bytes, 
        points: list, 
        severity: str, 
        description: str
    ) -> Optional[bytes]:
        """
        Create a simple annotated image with circles at defect points.
        Used when SAM is not available.
        """
        try:
            from PIL import Image, ImageDraw, ImageFont
            import io
            
            # Severity to color mapping - using bright, high-contrast colors
            colors = {
                "CRITICAL": (255, 0, 0),      # Bright red
                "HIGH": (255, 0, 255),         # Magenta (visible on yellow)
                "MEDIUM": (0, 255, 255),       # Cyan (visible on yellow backgrounds)
                "LOW": (0, 255, 0),             # Bright green
            }
            color = colors.get(severity, colors["MEDIUM"])
            outline_color = (0, 0, 0)  # Black outline for contrast
            
            # Open image
            img = Image.open(io.BytesIO(image_bytes)).convert("RGBA")
            draw = ImageDraw.Draw(img)
            w, h = img.size
            
            # Draw circles at defect points
            for x_pct, y_pct in points:
                x = int(x_pct * w / 100)
                y = int(y_pct * h / 100)
                radius = min(w, h) // 6  # Larger radius for visibility
                
                # Draw black outline circle first (thicker)
                draw.ellipse(
                    [(x - radius - 3, y - radius - 3), (x + radius + 3, y + radius + 3)],
                    outline=outline_color,
                    width=6
                )
                
                # Draw colored circle on top
                draw.ellipse(
                    [(x - radius, y - radius), (x + radius, y + radius)],
                    outline=color,
                    width=5
                )
                
                # Draw crosshair with black outline
                cross_size = radius
                # Black outline
                draw.line([(x - cross_size, y), (x + cross_size, y)], fill=outline_color, width=6)
                draw.line([(x, y - cross_size), (x, y + cross_size)], fill=outline_color, width=6)
                # Colored line on top
                draw.line([(x - cross_size, y), (x + cross_size, y)], fill=color, width=4)
                draw.line([(x, y - cross_size), (x, y + cross_size)], fill=color, width=4)
            
            # Add label at top
            label = f"[{severity}] {description[:40]}"
            text_bbox = draw.textbbox((0, 0), label)
            text_h = text_bbox[3] - text_bbox[1]
            
            # Draw label background
            draw.rectangle([(0, 0), (w, text_h + 16)], fill=(0, 0, 0, 200))
            draw.text((10, 8), label, fill=color)
            
            # Save to bytes
            output = io.BytesIO()
            img.save(output, format="PNG")
            output.seek(0)
            return output.getvalue()
            
        except Exception as e:
            logger.warning(f"Failed to create simple annotation: {e}")
            return None
    
    def extract_entities(self, content: str) -> Dict[str, List[str]]:
        """Extract potential compliance-related entities from content."""
        entities = {
            "emails": re.findall(r'[\w\.-]+@[\w\.-]+\.\w+', content),
            "phone_numbers": re.findall(r'\b\d{3}[-.]?\d{3}[-.]?\d{4}\b', content),
            "ssn_patterns": re.findall(r'\b\d{3}-\d{2}-\d{4}\b', content),
            "credit_cards": re.findall(r'\b\d{4}[-\s]?\d{4}[-\s]?\d{4}[-\s]?\d{4}\b', content),
            "dates": re.findall(r'\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b', content),
            "ip_addresses": re.findall(r'\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b', content),
        }
        return entities
