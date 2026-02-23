"""
Annotated PDF Generator - Creates violation-highlighted PDFs with VLM image tags.
"""
from pathlib import Path
from typing import Dict, List, Any, Tuple, Optional
import fitz  # PyMuPDF

from .styles import ReportStyles


class AnnotatedPDFGenerator:
    """Generates annotated PDFs with violation highlights and VLM image tags."""
    
    # Severity to color mapping (RGB tuples for PyMuPDF)
    SEVERITY_COLORS = {
        "CRITICAL": (1, 0.2, 0.2),      # Red
        "HIGH": (1, 0.5, 0.1),          # Orange
        "MEDIUM": (1, 0.9, 0.2),        # Yellow
        "LOW": (0.2, 0.8, 0.2),         # Green
    }
    
    # VLM tag styling
    VLM_TAG_BG_COLOR = (0.9, 0.1, 0.1)  # Red background
    VLM_TAG_TEXT_COLOR = (1, 1, 1)       # White text
    
    def __init__(self):
        self.annotations_added = 0
        self.image_tags_added = 0
    
    def create_annotated_pdf(
        self,
        input_pdf_bytes: bytes,
        violations: List[Dict[str, Any]],
        output_path: Path,
        image_blocks: Optional[List[Any]] = None
    ) -> Path:
        """
        Create an annotated PDF with highlighted violations and VLM image tags.
        
        Args:
            input_pdf_bytes: Original PDF file bytes
            violations: List of violations with evidence text
            output_path: Where to save annotated PDF
            image_blocks: Optional list of ImageBlock objects with VLM analysis
            
        Returns:
            Path to annotated PDF
        """
        doc = fitz.open(stream=input_pdf_bytes, filetype="pdf")
        self.annotations_added = 0
        self.image_tags_added = 0
        
        # Annotate text-based violations
        for violation in violations:
            self._annotate_violation(doc, violation)
        
        # Annotate images with VLM-detected issues
        if image_blocks:
            self._annotate_images(doc, image_blocks, input_pdf_bytes)
        
        # Add legend on first page (now includes VLM tag info)
        self._add_legend(doc, has_image_tags=self.image_tags_added > 0)
        
        doc.save(str(output_path))
        doc.close()
        
        return output_path
    
    def _annotate_images(self, doc: fitz.Document, image_blocks: List[Any], pdf_bytes: bytes):
        """Add text tags to images with VLM-detected violations and optionally replace with annotated images."""
        for img_block in image_blocks:
            # Check if image has VLM analysis with issues
            analysis = getattr(img_block, 'analysis', None)
            if analysis is None:
                continue
            
            detected_issues = getattr(analysis, 'detected_issues', [])
            if not detected_issues:
                continue
            
            severity = getattr(analysis, 'severity', 'MEDIUM')
            if severity == 'NONE':
                continue
            
            page_num = getattr(img_block, 'page_num', 1) - 1  # 0-indexed
            if page_num < 0 or page_num >= len(doc):
                continue
            
            page = doc[page_num]
            img_xref = getattr(img_block, 'xref', None)
            bbox = getattr(img_block, 'bbox', None)
            annotated_bytes = getattr(img_block, 'annotated_bytes', None)
            
            # Try to get bbox from xref if not available
            if not bbox or bbox == (0, 0, getattr(img_block, 'width', 0), getattr(img_block, 'height', 0)):
                if img_xref:
                    img_info = page.get_image_info(xrefs=True)
                    for info in img_info:
                        if info.get('xref') == img_xref:
                            bbox = info.get('bbox')
                            break
            
            if not bbox:
                continue
            
            try:
                # If we have an annotated image (from SAM), overlay it on the PDF
                if annotated_bytes:
                    try:
                        # Insert the annotated image over the original
                        img_rect = fitz.Rect(bbox)
                        page.insert_image(img_rect, stream=annotated_bytes)
                        self.image_tags_added += 1
                    except Exception as overlay_err:
                        # Fall back to just adding a tag
                        self._add_image_violation_tag(
                            page, bbox, detected_issues, severity, analysis
                        )
                        self.image_tags_added += 1
                else:
                    # No annotated image, just add violation tag
                    self._add_image_violation_tag(
                        page, bbox, detected_issues, severity, analysis
                    )
                    self.image_tags_added += 1
                    
            except Exception as e:
                continue
    
    def _add_image_violation_tag(
        self, 
        page: fitz.Page, 
        image_bbox: Tuple[float, float, float, float],
        issues: List[str],
        severity: str,
        analysis: Any
    ):
        """Add a text tag near an image indicating VLM-detected violation."""
        # Get severity color
        color = self.SEVERITY_COLORS.get(severity, (1, 0.5, 0))
        
        # Create tag text
        primary_issue = issues[0][:40] if issues else "Issue detected"
        tag_text = f"⚠ VLM: {primary_issue}"
        if len(issues) > 1:
            tag_text += f" (+{len(issues)-1} more)"
        
        # Position tag at top-left of image
        x0, y0, x1, y1 = image_bbox
        tag_width = min(len(tag_text) * 5 + 20, x1 - x0)
        tag_height = 18
        
        # Tag rectangle (positioned at top of image)
        tag_rect = fitz.Rect(x0, y0, x0 + tag_width, y0 + tag_height)
        
        # Draw tag background
        shape = page.new_shape()
        shape.draw_rect(tag_rect)
        shape.finish(color=color, fill=color, width=0)
        shape.commit()
        
        # Add tag text
        page.insert_text(
            (x0 + 4, y0 + 12),
            tag_text,
            fontsize=8,
            fontname="helv",
            color=(1, 1, 1)  # White text
        )
        
        # Add border around image to indicate violation
        border_rect = fitz.Rect(x0 - 2, y0 - 2, x1 + 2, y1 + 2)
        shape = page.new_shape()
        shape.draw_rect(border_rect)
        shape.finish(color=color, fill=None, width=2)
        shape.commit()
        
        # Add popup comment with full details
        description = getattr(analysis, 'description', '')
        all_issues = "\n- ".join(issues) if issues else "No specific issues"
        comment_text = f"VLM Image Analysis ({severity})\n\n"
        comment_text += f"Description: {description[:200]}\n\n"
        comment_text += f"Issues Found:\n- {all_issues}\n\n"
        comment_text += "Recommendation: Conduct physical inspection of identified area."
        
        # Add comment annotation at corner of image
        try:
            comment = page.add_text_annot(
                (x1, y0),
                comment_text,
                icon="Comment"
            )
            comment.set_info(title=f"VLM Detection: {severity}")
            comment.update()
        except:
            pass  # Skip if annotation fails
    
    def _annotate_violation(self, doc: fitz.Document, violation: Dict):
        """Add annotation for a single violation."""
        evidence = violation.get('evidence', '')
        severity = violation.get('severity', 'MEDIUM')
        title = violation.get('title', 'Violation')
        section = violation.get('section', '')
        remedy = violation.get('remedy', '')
        description = violation.get('description', '')
        framework = violation.get('framework', '')  # Get framework name
        
        if not evidence or len(evidence) < 3:
            # Try using description if evidence is empty
            evidence = description[:100] if description else ''
        
        if not evidence or len(evidence) < 3:
            return
        
        # Search for evidence text in all pages
        color = self.SEVERITY_COLORS.get(severity, (1, 1, 0))
        found = False
        
        for page_num, page in enumerate(doc):
            # Try multiple search strategies
            text_instances = []
            
            # Strategy 1: Search for first 50 chars
            text_instances.extend(page.search_for(evidence[:50]))
            
            # Strategy 2: Search for first 30 chars (shorter match)
            if not text_instances and len(evidence) > 30:
                text_instances.extend(page.search_for(evidence[:30]))
            
            # Strategy 3: Search for key phrases from evidence
            if not text_instances:
                # Extract potential key phrases (words with 6+ chars)
                words = [w for w in evidence.split() if len(w) >= 6]
                for word in words[:3]:  # Try first 3 long words
                    instances = page.search_for(word)
                    if instances:
                        text_instances.extend(instances[:1])  # Take first match
                        break
            
            # Only process FIRST match to avoid duplicates
            if text_instances:
                inst = text_instances[0]
                # Add highlight annotation
                try:
                    highlight = page.add_highlight_annot(inst)
                    highlight.set_colors(stroke=color)
                    highlight.set_opacity(0.4)
                    highlight.update()
                    
                    # Add comment annotation - NO severity in body (it's in title)
                    framework_info = f"Framework: {framework}\n" if framework else ""
                    comment_text = f"{title}\n\n{framework_info}Section: {section}\n\nRemedy: {remedy}"
                    comment = page.add_text_annot(
                        (inst.x1, inst.y0),
                        comment_text,
                        icon="Comment"
                    )
                    # Severity shown ONLY in title
                    framework_tag = f"{framework} - " if framework else ""
                    comment.set_info(title=f"[{severity}] {framework_tag}{title}")
                    comment.update()
                    
                    self.annotations_added += 1
                    found = True
                except Exception as e:
                    pass
        
        # Fallback: Add sticky note on first page if text not found
        if not found and len(doc) > 0:
            try:
                page = doc[0]
                # Add a sticky note in the margin
                y_offset = 100 + (self.annotations_added * 80)  # Stack notes vertically
                if y_offset < page.rect.height - 50:
                    framework_info = f"Framework: {framework}\n" if framework else ""
                    comment_text = f"[{severity}] {title}\n\n{framework_info}Section: {section}\n\nEvidence: {evidence[:100]}\n\nRemedy: {remedy}"
                    comment = page.add_text_annot(
                        (page.rect.width - 30, y_offset),
                        comment_text,
                        icon="Note"
                    )
                    framework_tag = f"{framework} - " if framework else ""
                    comment.set_info(title=f"{framework_tag}{severity}: {title} (text not found in PDF)")
                    comment.update()
                    self.annotations_added += 1
            except:
                pass
    
    def _add_legend(self, doc: fitz.Document, has_image_tags: bool = False):
        """Add a legend to the first page."""
        if len(doc) == 0:
            return
        
        page = doc[0]
        
        # Calculate legend height based on content
        legend_height = 110 if has_image_tags else 100
        
        # Create legend box
        legend_rect = fitz.Rect(10, 10, 220, legend_height)
        
        # Draw legend background
        shape = page.new_shape()
        shape.draw_rect(legend_rect)
        shape.finish(color=(0.2, 0.2, 0.2), fill=(1, 1, 1), width=0.5)
        shape.commit()
        
        # Add legend title
        page.insert_text(
            (15, 25),
            "Violation Legend",
            fontsize=10,
            fontname="helv",
            color=(0, 0, 0)
        )
        
        # Add legend items
        y_pos = 40
        for severity, color in self.SEVERITY_COLORS.items():
            # Draw color box
            color_rect = fitz.Rect(15, y_pos - 8, 30, y_pos + 2)
            shape = page.new_shape()
            shape.draw_rect(color_rect)
            shape.finish(color=color, fill=color)
            shape.commit()
            
            # Add label
            page.insert_text(
                (35, y_pos),
                severity,
                fontsize=8,
                fontname="helv",
                color=(0, 0, 0)
            )
            y_pos += 15
        
        # Add VLM tag indicator if applicable
        if has_image_tags:
            page.insert_text(
                (15, y_pos + 5),
                "⚠ VLM = AI Image Analysis",
                fontsize=7,
                fontname="helv",
                color=(0.5, 0, 0)
            )
    
    def annotate_from_text_blocks(
        self,
        input_pdf_bytes: bytes,
        text_blocks: List[Any],
        violations: List[Dict],
        output_path: Path,
        image_blocks: Optional[List[Any]] = None
    ) -> Path:
        """
        Annotate PDF using pre-extracted text blocks with positions.
        
        Args:
            input_pdf_bytes: Original PDF bytes
            text_blocks: List of TextBlock objects with positions
            violations: List of violations
            output_path: Output path
            image_blocks: Optional list of ImageBlock objects with VLM analysis
            
        Returns:
            Path to annotated PDF
        """
        doc = fitz.open(stream=input_pdf_bytes, filetype="pdf")
        
        for violation in violations:
            evidence = violation.get('evidence', '')
            page_num = violation.get('page_num')
            bbox = violation.get('bbox')
            
            if bbox and page_num and page_num <= len(doc):
                page = doc[page_num - 1]
                rect = fitz.Rect(bbox)
                
                severity = violation.get('severity', 'MEDIUM')
                color = self.SEVERITY_COLORS.get(severity, (1, 1, 0))
                
                highlight = page.add_highlight_annot(rect)
                highlight.set_colors(stroke=color)
                highlight.set_opacity(0.4)
                highlight.update()
            else:
                # Fall back to text search
                self._annotate_violation(doc, violation)
        
        # Annotate images with VLM-detected issues
        if image_blocks:
            self._annotate_images(doc, image_blocks, input_pdf_bytes)
        
        self._add_legend(doc, has_image_tags=self.image_tags_added > 0)
        doc.save(str(output_path))
        doc.close()
        
        return output_path
    
    def create_summary_page(
        self,
        violations: List[Dict],
        output_path: Path
    ) -> Path:
        """Create a summary page with all violations listed."""
        doc = fitz.open()
        page = doc.new_page()
        
        # Title
        page.insert_text(
            (50, 50),
            "Violation Summary",
            fontsize=20,
            fontname="helv",
            color=(0.1, 0.2, 0.5)
        )
        
        y_pos = 90
        for i, v in enumerate(violations[:20]):  # Limit to 20 per page
            severity = v.get('severity', 'MEDIUM')
            color = self.SEVERITY_COLORS.get(severity, (0.5, 0.5, 0.5))
            
            text = f"{i+1}. [{severity}] {v.get('title', '')[:50]}"
            page.insert_text(
                (50, y_pos),
                text,
                fontsize=10,
                fontname="helv",
                color=color
            )
            y_pos += 20
            
            if y_pos > 780:
                page = doc.new_page()
                y_pos = 50
        
        doc.save(str(output_path))
        doc.close()
        
        return output_path

