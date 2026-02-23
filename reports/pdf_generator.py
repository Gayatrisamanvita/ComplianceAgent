"""
PDF Report Generator - Creates beautiful consolidated compliance reports.
"""
from pathlib import Path
from typing import Dict, List, Any
from datetime import datetime
import io

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch, mm
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    PageBreak, Image, HRFlowable
)
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT

from .styles import ReportStyles


class PDFReportGenerator:
    """Generates consolidated compliance audit PDF reports."""
    
    def __init__(self):
        self.styles = getSampleStyleSheet()
        self._setup_custom_styles()
    
    def _setup_custom_styles(self):
        """Setup custom paragraph styles."""
        self.styles.add(ParagraphStyle(
            name='ReportTitle',
            parent=self.styles['Heading1'],
            fontSize=28,
            textColor=ReportStyles.PRIMARY,
            spaceAfter=20,
            alignment=TA_CENTER,
        ))
        
        self.styles.add(ParagraphStyle(
            name='ReportSubtitle',
            parent=self.styles['Normal'],
            fontSize=14,
            textColor=ReportStyles.TEXT_SECONDARY,
            spaceAfter=30,
            alignment=TA_CENTER,
        ))
        
        self.styles.add(ParagraphStyle(
            name='SectionHeader',
            parent=self.styles['Heading2'],
            fontSize=16,
            textColor=ReportStyles.PRIMARY,
            spaceBefore=20,
            spaceAfter=10,
            borderPadding=5,
        ))
        
        self.styles.add(ParagraphStyle(
            name='SubsectionHeader',
            parent=self.styles['Heading3'],
            fontSize=13,
            textColor=ReportStyles.SECONDARY,
            spaceBefore=15,
            spaceAfter=8,
        ))
        
        self.styles.add(ParagraphStyle(
            name='ReportBodyText',
            parent=self.styles['Normal'],
            fontSize=10,
            textColor=ReportStyles.TEXT_PRIMARY,
            spaceAfter=8,
            leading=14,
        ))
        
        self.styles.add(ParagraphStyle(
            name='ScoreDisplay',
            parent=self.styles['Normal'],
            fontSize=48,
            alignment=TA_CENTER,
            spaceAfter=10,
        ))
    
    def generate_report(
        self,
        judgment: Dict[str, Any],
        reports: List[Dict[str, Any]],
        output_path: Path,
        image_blocks: List[Any] = None
    ) -> Path:
        """
        Generate a consolidated compliance audit report.
        
        Args:
            judgment: Final judgment from judge agent
            reports: List of compliance reports
            output_path: Where to save the PDF
            image_blocks: Optional list of ImageBlock objects with VLM analysis
            
        Returns:
            Path to generated PDF
        """
        doc = SimpleDocTemplate(
            str(output_path),
            pagesize=A4,
            rightMargin=0.75*inch,
            leftMargin=0.75*inch,
            topMargin=0.85*inch,
            bottomMargin=0.85*inch
        )
        
        # Custom page draw function for borders and page numbers
        def add_page_borders(canvas, doc):
            """Add dark blue header and footer borders with page numbers."""
            canvas.saveState()
            width, height = A4
            border_color = ReportStyles.PRIMARY
            border_height = 60  # Double width borders
            
            # Top border
            canvas.setFillColor(border_color)
            canvas.rect(0, height - border_height, width, border_height, fill=True, stroke=False)
            
            # Bottom border
            canvas.rect(0, 0, width, border_height, fill=True, stroke=False)
            
            # Footer content (on top of bottom border)
            footer_y = 22  # Centered in thicker footer
            
            # TCS Confidential - left side
            canvas.setFillColor(ReportStyles.TEXT_LIGHT)
            canvas.setFont('Helvetica', 8)
            canvas.drawString(0.5*inch, footer_y, "TCS Confidential")
            
            # Page number - right side
            page_num = canvas.getPageNumber()
            canvas.drawRightString(width - 0.5*inch, footer_y, f"Page {page_num}")
            
            canvas.restoreState()
        
        story = []
        
        # Title page
        story.extend(self._create_title_page(judgment))
        
        # Validation summary
        story.extend(self._create_validation_summary(judgment))
        
        # Executive summary
        story.extend(self._create_executive_summary(judgment, reports))
        
        # Violations overview table
        story.extend(self._create_violations_overview(reports))
        
        # VLM Visual Findings section (if images with issues exist)
        if image_blocks:
            vlm_section = self._create_vlm_findings(image_blocks)
            if vlm_section:
                story.append(PageBreak())
                story.extend(vlm_section)
        
        # Detailed reports per framework
        for report in reports:
            story.append(PageBreak())
            story.extend(self._create_framework_report(report))
        
        # Recommendations
        story.append(PageBreak())
        story.extend(self._create_recommendations(judgment))
        
        # Build PDF with page borders
        doc.build(story, onFirstPage=add_page_borders, onLaterPages=add_page_borders)
        
        return output_path
    
    def _create_title_page(self, judgment: Dict) -> List:
        """Create a beautiful title page."""
        elements = []
        
        elements.append(Spacer(1, 0.8*inch))
        
        # Main title with decorative styling
        elements.append(Paragraph("COMPLIANCE AUDIT REPORT", self.styles['ReportTitle']))
        elements.append(Spacer(1, 0.15*inch))
        
        # Subtitle
        subtitle_style = ParagraphStyle(
            'TitleSubtext',
            parent=self.styles['Normal'],
            fontSize=12,
            textColor=ReportStyles.TEXT_SECONDARY,
            alignment=TA_CENTER,
            spaceAfter=10,
        )
        elements.append(Paragraph("Comprehensive Compliance Assessment", subtitle_style))
        elements.append(Spacer(1, 0.4*inch))
        
        # Decorative line
        elements.append(HRFlowable(width="60%", color=ReportStyles.PRIMARY, thickness=2))
        elements.append(Spacer(1, 0.5*inch))
        
        # Score display in a styled box - Compliance Score (from violations)
        compliance_score = judgment.get('compliance_score', judgment.get('final_score', 0))
        compliance_status = judgment.get('compliance_status', judgment.get('final_status', 'UNKNOWN'))
        score_color = ReportStyles.get_score_color(compliance_score)
        
        # Large compliance score - with proper spacing
        score_style = ParagraphStyle(
            'LargeScore',
            parent=self.styles['Normal'],
            fontSize=42,
            textColor=score_color,
            alignment=TA_CENTER,
            fontName='Helvetica-Bold',
            spaceAfter=30,  # Add space after the score
        )
        elements.append(Paragraph(f"{compliance_score}/10", score_style))
        
        # Explicit spacer between score and label
        elements.append(Spacer(1, 0.5*inch))
        
        # Score label - below score
        label_style = ParagraphStyle(
            'ScoreLabel',
            parent=self.styles['Normal'],
            fontSize=12,
            textColor=ReportStyles.TEXT_SECONDARY,
            alignment=TA_CENTER,
            spaceBefore=15,  # Add space before the label
        )
        elements.append(Paragraph("Compliance Score", label_style))
        
        # Explicit spacer between label and status
        elements.append(Spacer(1, 0.2*inch))
        
        # Compliance Status badge
        status_color = ReportStyles.get_status_color(compliance_status)
        status_style = ParagraphStyle(
            'StatusBadge',
            parent=self.styles['Normal'],
            fontSize=16,
            textColor=status_color,
            alignment=TA_CENTER,
            fontName='Helvetica-Bold',
        )
        elements.append(Paragraph(f"[ {compliance_status} ]", status_style))
        
        elements.append(Spacer(1, 0.4*inch))
        
        # Decorative line
        elements.append(HRFlowable(width="60%", color=ReportStyles.PRIMARY, thickness=2))
        elements.append(Spacer(1, 0.4*inch))
        
        # Date and time in elegant format
        date_style = ParagraphStyle(
            'DateStyle',
            parent=self.styles['Normal'],
            fontSize=11,
            textColor=ReportStyles.TEXT_SECONDARY,
            alignment=TA_CENTER,
        )
        elements.append(Paragraph(
            f"Generated on {datetime.now().strftime('%B %d, %Y')}",
            date_style
        ))
        elements.append(Paragraph(
            f"at {datetime.now().strftime('%H:%M')}",
            date_style
        ))
        
        elements.append(Spacer(1, 0.8*inch))
        
        # Footer note
        footer_style = ParagraphStyle(
            'FooterNote',
            parent=self.styles['Normal'],
            fontSize=9,
            textColor=ReportStyles.TEXT_SECONDARY,
            alignment=TA_CENTER,
        )
        elements.append(Paragraph(
            "This report was generated by the Meta-Compliance Audit Agent",
            footer_style
        ))
        
        elements.append(PageBreak())
        
        return elements
    
    def _create_validation_summary(self, judgment: Dict) -> List:
        """Create compliance summary and report quality sections."""
        elements = []
        
        # Extract dual evaluation scores
        compliance_score = judgment.get('compliance_score', judgment.get('final_score', 0))
        compliance_status = judgment.get('compliance_status', judgment.get('final_status', 'UNKNOWN'))
        report_quality = judgment.get('report_quality_score', 8)
        report_valid = judgment.get('report_valid', True)
        approved = judgment.get('approved', False)
        
        # Compliance Assessment (from Violations)
        elements.append(Paragraph("Compliance Assessment", self.styles['SectionHeader']))
        
        compliance_data = [
            ['Compliance Score', f"{compliance_score}/10"],
            ['Compliance Status', compliance_status],
            ['Approved', '✓ Yes' if approved else '✗ No'],
        ]
        
        compliance_table = Table(compliance_data, colWidths=[2.5*inch, 2*inch])
        compliance_style = self._get_table_style([['', '']] + compliance_data)
        
        # Color the status based on value
        status_color = ReportStyles.get_status_color(compliance_status)
        compliance_style.add('TEXTCOLOR', (1, 1), (1, 1), status_color)
        compliance_style.add('FONTNAME', (1, 1), (1, 1), 'Helvetica-Bold')
        compliance_style.add('TEXTCOLOR', (1, 2), (1, 2), ReportStyles.PASS if approved else ReportStyles.FAIL)
        
        compliance_table.setStyle(compliance_style)
        elements.append(compliance_table)
        elements.append(Spacer(1, 0.2*inch))
        
        # Report Quality Assessment (from LLM Judge)
        elements.append(Paragraph("Report Quality Assessment", self.styles['SubsectionHeader']))
        
        quality_data = [
            ['Report Quality Score', f"{report_quality}/10"],
            ['Report Valid', '✓ Yes' if report_valid else '✗ No'],
        ]
        
        quality_table = Table(quality_data, colWidths=[2.5*inch, 2*inch])
        quality_style = self._get_table_style([['', '']] + quality_data)
        quality_style.add('TEXTCOLOR', (1, 1), (1, 1), ReportStyles.PASS if report_quality >= 7 else (ReportStyles.MEDIUM if report_quality >= 5 else ReportStyles.FAIL))
        quality_style.add('TEXTCOLOR', (1, 1), (1, 1), ReportStyles.PASS if report_valid else ReportStyles.FAIL)
        
        quality_table.setStyle(quality_style)
        elements.append(quality_table)
        elements.append(Spacer(1, 0.3*inch))
        
        # Compliance Summary (from Compliance Agents)
        elements.append(Paragraph("Compliance Summary", self.styles['SectionHeader']))
        
        # Create summary table
        scores = judgment.get('framework_scores', {})
        violations = judgment.get('total_violations', {})
        
        data = [['Framework', 'Score', 'Status']]
        for framework, score in scores.items():
            if score >= 8:
                status = 'PASS'
            elif score >= 5:
                status = 'WARNING'
            else:
                status = 'FAIL'
            data.append([framework, f"{score}/10", status])
        
        if data[1:]:
            table = Table(data, colWidths=[2.5*inch, 1.5*inch, 1.5*inch])
            table.setStyle(self._get_table_style(data))
            elements.append(table)
        
        elements.append(Spacer(1, 0.3*inch))
        
        # Violation counts
        elements.append(Paragraph("Violation Summary", self.styles['SubsectionHeader']))
        
        viol_data = [
            ['Severity', 'Count'],
            ['Critical', str(violations.get('critical', 0))],
            ['High', str(violations.get('high', 0))],
            ['Medium', str(violations.get('medium', 0))],
            ['Low', str(violations.get('low', 0))],
            ['Total', str(violations.get('total', 0))],
        ]
        
        viol_table = Table(viol_data, colWidths=[2*inch, 1.5*inch])
        viol_style = self._get_table_style(viol_data)
        
        # Color-code severity rows
        viol_style.add('TEXTCOLOR', (0, 1), (0, 1), ReportStyles.CRITICAL)
        viol_style.add('TEXTCOLOR', (0, 2), (0, 2), ReportStyles.HIGH)
        viol_style.add('TEXTCOLOR', (0, 3), (0, 3), ReportStyles.MEDIUM)
        viol_style.add('TEXTCOLOR', (0, 4), (0, 4), ReportStyles.LOW)
        
        viol_table.setStyle(viol_style)
        elements.append(viol_table)
        
        return elements
    
    def _create_executive_summary(self, judgment: Dict, reports: List) -> List:
        """Create executive summary section."""
        elements = []
        
        elements.append(Spacer(1, 0.3*inch))
        elements.append(Paragraph("Executive Summary", self.styles['SectionHeader']))
        
        notes = judgment.get('validation_notes', '')
        elements.append(Paragraph(notes, self.styles['ReportBodyText']))
        
        # Cross-framework issues
        cross_issues = judgment.get('cross_framework_issues', [])
        if cross_issues:
            elements.append(Paragraph("Cross-Framework Issues", self.styles['SubsectionHeader']))
            for issue in cross_issues:
                elements.append(Paragraph(f"• {issue}", self.styles['ReportBodyText']))
        
        return elements
    
    def _create_violations_overview(self, reports: List) -> List:
        """Create consolidated violations table."""
        elements = []
        
        elements.append(Spacer(1, 0.3*inch))
        elements.append(Paragraph("All Violations", self.styles['SectionHeader']))
        
        data = [['ID', 'Framework', 'Severity', 'Title', 'Section']]
        
        # Create a wrap style for table cells
        cell_style = ParagraphStyle(
            'ViolationsTableCell',
            parent=self.styles['Normal'],
            fontSize=8,
            leading=10,
            textColor=ReportStyles.TEXT_PRIMARY,
        )
        
        for report in reports:
            for v in report.get('violations', []):
                # Wrap text in Paragraphs for proper text wrapping
                data.append([
                    Paragraph(str(v.get('id', '')), cell_style),
                    Paragraph(str(report.get('framework', '')), cell_style),
                    Paragraph(str(v.get('severity', '')), cell_style),
                    Paragraph(str(v.get('title', ''))[:35], cell_style),
                    Paragraph(str(v.get('section', ''))[:25], cell_style),
                ])
        
        if len(data) > 1:
            # Adjusted column widths to fit page properly
            col_widths = [0.7*inch, 0.7*inch, 0.65*inch, 2.2*inch, 1.0*inch]
            table = Table(data, colWidths=col_widths)
            style = self._get_table_style(data)
            
            # Color severity column
            for i, row in enumerate(data[1:], start=1):
                severity_text = row[2].text if hasattr(row[2], 'text') else str(row[2])
                color = ReportStyles.get_severity_color(severity_text)
                style.add('TEXTCOLOR', (2, i), (2, i), color)
                style.add('FONTNAME', (2, i), (2, i), 'Helvetica-Bold')
            
            table.setStyle(style)
            elements.append(table)
        else:
            elements.append(Paragraph("No violations found.", self.styles['ReportBodyText']))
        
        return elements
    
    def _create_framework_report(self, report: Dict) -> List:
        """Create detailed report for a single framework."""
        elements = []
        
        framework = report.get('framework', 'Unknown')
        score = report.get('overall_score', 0)
        status = report.get('status', 'UNKNOWN')
        
        # Framework header
        elements.append(Paragraph(f"{framework} Compliance Report", self.styles['SectionHeader']))
        
        # Score and status
        score_color = ReportStyles.get_score_color(score)
        status_text = f"<font color='{score_color.hexval()}'>Score: {score}/10 - {status}</font>"
        elements.append(Paragraph(status_text, self.styles['ReportBodyText']))
        
        # Summary
        elements.append(Paragraph("Summary", self.styles['SubsectionHeader']))
        elements.append(Paragraph(report.get('summary', 'No summary available.'), self.styles['ReportBodyText']))
        
        # Violations for this framework
        violations = report.get('violations', [])
        if violations:
            elements.append(Paragraph("Violations", self.styles['SubsectionHeader']))
            
            for v in violations:
                severity = v.get('severity', 'MEDIUM')
                severity_color = ReportStyles.get_severity_color(severity)
                severity_bg = ReportStyles.get_severity_bg(severity)
                
                # Create a beautiful violation card as table
                wrap_style = ParagraphStyle(
                    'ViolationCell',
                    parent=self.styles['Normal'],
                    fontSize=9,
                    leading=12,
                    textColor=ReportStyles.TEXT_PRIMARY,
                )
                
                header_style = ParagraphStyle(
                    'ViolationHeader',
                    parent=self.styles['Normal'],
                    fontSize=10,
                    leading=12,
                    textColor=ReportStyles.TEXT_LIGHT,
                    fontName='Helvetica-Bold',
                )
                
                # Title row with severity badge
                title_text = f"[{severity}] {v.get('title', 'Violation')}"
                
                # Build violation table with header row
                violation_data = [
                    [Paragraph(title_text, header_style), ''],
                    ['Section', Paragraph(str(v.get('section', 'N/A')), wrap_style)],
                    ['Description', Paragraph(str(v.get('description', ''))[:250], wrap_style)],
                    ['Evidence', Paragraph(str(v.get('evidence', ''))[:200], wrap_style)],
                    ['Remedy', Paragraph(str(v.get('remedy', '')), wrap_style)],
                ]
                
                violation_table = Table(violation_data, colWidths=[1.2*inch, 4.5*inch])
                violation_table.setStyle(TableStyle([
                    # Header row - colored based on severity
                    ('BACKGROUND', (0, 0), (-1, 0), severity_color),
                    ('TEXTCOLOR', (0, 0), (-1, 0), ReportStyles.TEXT_LIGHT),
                    ('SPAN', (0, 0), (-1, 0)),
                    ('ALIGN', (0, 0), (-1, 0), 'LEFT'),
                    
                    # Label column styling
                    ('FONTNAME', (0, 1), (0, -1), 'Helvetica-Bold'),
                    ('FONTSIZE', (0, 1), (0, -1), 9),
                    ('TEXTCOLOR', (0, 1), (0, -1), ReportStyles.SECONDARY),
                    ('BACKGROUND', (0, 1), (0, -1), ReportStyles.BG_LIGHT),
                    
                    # Content column
                    ('BACKGROUND', (1, 1), (1, -1), ReportStyles.BG_WHITE),
                    
                    # Borders
                    ('BOX', (0, 0), (-1, -1), 1.5, severity_color),
                    ('LINEBELOW', (0, 0), (-1, 0), 2, severity_color),
                    ('INNERGRID', (0, 1), (-1, -1), 0.5, ReportStyles.TABLE_BORDER),
                    
                    # Padding and alignment
                    ('VALIGN', (0, 0), (-1, -1), 'TOP'),
                    ('TOPPADDING', (0, 0), (-1, 0), 10),
                    ('BOTTOMPADDING', (0, 0), (-1, 0), 10),
                    ('LEFTPADDING', (0, 0), (-1, -1), 8),
                    ('RIGHTPADDING', (0, 0), (-1, -1), 8),
                    ('TOPPADDING', (0, 1), (-1, -1), 6),
                    ('BOTTOMPADDING', (0, 1), (-1, -1), 6),
                ]))
                elements.append(violation_table)
                elements.append(Spacer(1, 0.2*inch))
        
        return elements
    
    def _create_vlm_findings(self, image_blocks: List[Any]) -> List:
        """Create VLM visual findings section with annotated images."""
        import logging
        logger = logging.getLogger(__name__)
        
        elements = []
        
        # Filter for images with VLM analysis indicating issues
        images_with_issues = []
        for img in image_blocks:
            analysis = getattr(img, 'analysis', None)
            if analysis:
                severity = getattr(analysis, 'severity', 'NONE')
                issues = getattr(analysis, 'detected_issues', [])
                description = getattr(analysis, 'description', '')
                
                # Include if severity indicates issues OR if description mentions problems
                has_severity = severity not in ['NONE', 'LOW', '']
                has_issues = bool(issues)
                has_problem_keywords = any(kw in description.lower() for kw in 
                    ['crack', 'corrosion', 'damage', 'defect', 'deterioration', 'wear', 'issue'])
                
                if has_severity or has_issues or has_problem_keywords:
                    images_with_issues.append(img)
                    logger.info(f"Found image with issues: severity={severity}, issues={issues}, desc_keywords={has_problem_keywords}")
        
        logger.info(f"Total images with issues: {len(images_with_issues)}")
        
        if not images_with_issues:
            return []
        
        elements.append(Paragraph("Visual Inspection Findings", self.styles['SectionHeader']))
        elements.append(Paragraph(
            "The following images were analyzed using AI Vision (VLM) and defects were detected.",
            self.styles['ReportBodyText']
        ))
        elements.append(Spacer(1, 0.2*inch))
        
        for img in images_with_issues:
            analysis = img.analysis
            severity = getattr(analysis, 'severity', 'MEDIUM')
            issues = getattr(analysis, 'detected_issues', [])
            description = getattr(analysis, 'description', '')
            page_num = getattr(img, 'page_num', 0)
            
            # Use annotated image if available, otherwise original
            image_bytes = getattr(img, 'annotated_bytes', None) or getattr(img, 'bytes', None)
            
            if not image_bytes:
                logger.warning(f"No image bytes available for image on page {page_num}")
                continue
            
            logger.info(f"Adding image to report: page={page_num}, bytes_len={len(image_bytes)}")
            
            # Severity header first
            severity_color = ReportStyles.get_severity_color(severity)
            header_style = ParagraphStyle(
                'VLMHeader',
                parent=self.styles['Normal'],
                fontSize=11,
                textColor=severity_color,
                fontName='Helvetica-Bold',
                spaceBefore=10,
            )
            elements.append(Paragraph(
                f"[{severity}] Defect on Page {page_num}",
                header_style
            ))
            
            # Description
            if description:
                elements.append(Paragraph(description[:300], self.styles['ReportBodyText']))
            
            # Issues list
            if issues:
                issues_text = "Issues detected: " + ", ".join(issues[:3])
                if len(issues) > 3:
                    issues_text += f" (+{len(issues) - 3} more)"
                elements.append(Paragraph(issues_text, self.styles['ReportBodyText']))
            
            # Create image for PDF - with proper aspect ratio
            try:
                from PIL import Image as PILImage
                img_buffer = io.BytesIO(image_bytes)
                pil_img = PILImage.open(img_buffer)
                orig_width, orig_height = pil_img.size
                
                # Calculate scaled dimensions maintaining aspect ratio
                max_width = 5 * inch
                max_height = 4 * inch
                
                width_ratio = max_width / orig_width
                height_ratio = max_height / orig_height
                scale = min(width_ratio, height_ratio)
                
                scaled_width = orig_width * scale
                scaled_height = orig_height * scale
                
                # Reset buffer for reportlab
                img_buffer.seek(0)
                pdf_image = Image(img_buffer, width=scaled_width, height=scaled_height)
                pdf_image.hAlign = 'CENTER'
                
                # Add the image
                elements.append(Spacer(1, 0.1*inch))
                elements.append(pdf_image)
                elements.append(Spacer(1, 0.3*inch))
                
                logger.info(f"Successfully added image: {orig_width}x{orig_height} -> {scaled_width:.0f}x{scaled_height:.0f}")
                
            except Exception as e:
                logger.error(f"Failed to add image to report: {e}")
                # Add text placeholder instead
                elements.append(Paragraph(f"[Image could not be displayed: {str(e)[:50]}]", self.styles['ReportBodyText']))
            
            # Add separator
            elements.append(HRFlowable(width="80%", color=ReportStyles.TABLE_BORDER, thickness=0.5))
            elements.append(Spacer(1, 0.2*inch))
        
        return elements
    
    def _create_recommendations(self, judgment: Dict) -> List:
        """Create recommendations section."""
        elements = []
        
        elements.append(Paragraph("Recommendations", self.styles['SectionHeader']))
        
        recommendations = judgment.get('recommendations', [])
        if recommendations:
            for rec in recommendations:
                elements.append(Paragraph(f"• {rec}", self.styles['ReportBodyText']))
        else:
            elements.append(Paragraph("No specific recommendations.", self.styles['ReportBodyText']))
        
        return elements
    
    def _get_table_style(self, data: List) -> TableStyle:
        """Get enhanced table style with better formatting."""
        return TableStyle([
            # Header styling
            ('BACKGROUND', (0, 0), (-1, 0), ReportStyles.PRIMARY),
            ('TEXTCOLOR', (0, 0), (-1, 0), ReportStyles.TEXT_LIGHT),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, 0), 10),
            
            # Body styling
            ('FONTSIZE', (0, 1), (-1, -1), 9),
            ('FONTNAME', (0, 1), (-1, -1), 'Helvetica'),
            ('TEXTCOLOR', (0, 1), (-1, -1), ReportStyles.TEXT_PRIMARY),
            
            # Alignment
            ('ALIGN', (0, 0), (-1, 0), 'CENTER'),
            ('ALIGN', (0, 1), (-1, -1), 'LEFT'),
            ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
            
            # Borders - thicker outer border, subtle inner lines
            ('BOX', (0, 0), (-1, -1), 1.5, ReportStyles.PRIMARY),
            ('LINEBELOW', (0, 0), (-1, 0), 2, ReportStyles.PRIMARY),
            ('INNERGRID', (0, 1), (-1, -1), 0.5, ReportStyles.TABLE_BORDER),
            
            # Alternating row backgrounds
            ('ROWBACKGROUNDS', (0, 1), (-1, -1), [ReportStyles.BG_WHITE, ReportStyles.TABLE_ROW_ALT]),
            
            # Padding
            ('BOTTOMPADDING', (0, 0), (-1, 0), 10),
            ('TOPPADDING', (0, 0), (-1, 0), 10),
            ('BOTTOMPADDING', (0, 1), (-1, -1), 8),
            ('TOPPADDING', (0, 1), (-1, -1), 8),
            ('LEFTPADDING', (0, 0), (-1, -1), 8),
            ('RIGHTPADDING', (0, 0), (-1, -1), 8),
        ])
