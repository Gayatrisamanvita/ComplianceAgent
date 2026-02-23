"""
Enhanced Startup Pitch Deck Generator with Graphics
"""
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.enum.shapes import MSO_SHAPE
from pathlib import Path

# Paths
ASSETS_DIR = Path(r"C:\Users\Eshwar Vijay Dheeraj\.gemini\antigravity\scratch\compliance-audit-agent\assets")

# Create presentation
prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)

# Color scheme
DARK_BLUE = RGBColor(30, 58, 95)
LIGHT_BLUE = RGBColor(66, 133, 244)
TEAL = RGBColor(0, 150, 136)
GREEN = RGBColor(76, 175, 80)
ORANGE = RGBColor(255, 152, 0)
WHITE = RGBColor(255, 255, 255)
DARK_GRAY = RGBColor(50, 50, 50)


def add_image_slide(prs, image_path, title=None, subtitle=None, title_color=WHITE):
    """Add a slide with a full background image."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    
    # Add background image
    if Path(image_path).exists():
        slide.shapes.add_picture(
            str(image_path), 0, 0, 
            width=prs.slide_width, height=prs.slide_height
        )
    else:
        # Fallback background
        bg = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, prs.slide_width, prs.slide_height)
        bg.fill.solid()
        bg.fill.fore_color.rgb = DARK_BLUE
        bg.line.fill.background()
    
    if title:
        title_box = slide.shapes.add_textbox(Inches(0.5), Inches(2.8), Inches(12), Inches(1.5))
        tf = title_box.text_frame
        p = tf.paragraphs[0]
        p.text = title
        p.font.size = Pt(54)
        p.font.bold = True
        p.font.color.rgb = title_color
        p.alignment = PP_ALIGN.CENTER
    
    if subtitle:
        sub_box = slide.shapes.add_textbox(Inches(0.5), Inches(4.5), Inches(12), Inches(1))
        tf = sub_box.text_frame
        p = tf.paragraphs[0]
        p.text = subtitle
        p.font.size = Pt(26)
        p.font.color.rgb = RGBColor(220, 220, 220)
        p.alignment = PP_ALIGN.CENTER
    
    return slide


def add_split_slide(prs, title, bullet_points, image_path, image_right=True, accent_color=TEAL):
    """Add a slide with text on one side and image on the other."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    
    # Accent bar
    accent = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, Inches(0.12), prs.slide_height)
    accent.fill.solid()
    accent.fill.fore_color.rgb = accent_color
    accent.line.fill.background()
    
    # Title
    title_box = slide.shapes.add_textbox(Inches(0.4), Inches(0.3), Inches(12), Inches(0.8))
    tf = title_box.text_frame
    p = tf.paragraphs[0]
    p.text = title
    p.font.size = Pt(38)
    p.font.bold = True
    p.font.color.rgb = DARK_BLUE
    
    # Content positioning
    if image_right:
        text_left = Inches(0.5)
        text_width = Inches(6)
        img_left = Inches(7)
    else:
        text_left = Inches(6.5)
        text_width = Inches(6)
        img_left = Inches(0.5)
    
    # Bullet points
    content_box = slide.shapes.add_textbox(text_left, Inches(1.3), text_width, Inches(5.5))
    tf = content_box.text_frame
    tf.word_wrap = True
    
    for i, point in enumerate(bullet_points):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = f"• {point}"
        p.font.size = Pt(20)
        p.font.color.rgb = DARK_GRAY
        p.space_after = Pt(14)
    
    # Image
    if Path(image_path).exists():
        slide.shapes.add_picture(
            str(image_path), img_left, Inches(1.2),
            width=Inches(5.8), height=Inches(5.5)
        )
    
    return slide


def add_content_slide(prs, title, bullet_points, accent_color=TEAL):
    """Add a content slide with bullet points."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    
    # Decorative shapes
    circle1 = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(11), Inches(-1), Inches(3), Inches(3))
    circle1.fill.solid()
    circle1.fill.fore_color.rgb = RGBColor(230, 245, 255)
    circle1.line.fill.background()
    
    circle2 = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(10), Inches(5.5), Inches(2), Inches(2))
    circle2.fill.solid()
    circle2.fill.fore_color.rgb = RGBColor(240, 255, 245)
    circle2.line.fill.background()
    
    # Accent bar
    accent = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, Inches(0.12), prs.slide_height)
    accent.fill.solid()
    accent.fill.fore_color.rgb = accent_color
    accent.line.fill.background()
    
    # Title
    title_box = slide.shapes.add_textbox(Inches(0.4), Inches(0.3), Inches(12), Inches(0.8))
    tf = title_box.text_frame
    p = tf.paragraphs[0]
    p.text = title
    p.font.size = Pt(38)
    p.font.bold = True
    p.font.color.rgb = DARK_BLUE
    
    # Bullet points
    content_box = slide.shapes.add_textbox(Inches(0.6), Inches(1.3), Inches(10.5), Inches(5.5))
    tf = content_box.text_frame
    tf.word_wrap = True
    
    for i, point in enumerate(bullet_points):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = f"• {point}"
        p.font.size = Pt(22)
        p.font.color.rgb = DARK_GRAY
        p.space_after = Pt(16)
    
    return slide


def add_two_column_slide(prs, title, left_title, left_points, right_title, right_points):
    """Add a two-column slide with decorative elements."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    
    # Decorative background elements
    rect = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(6.4), Inches(1), Inches(0.05), Inches(5.5))
    rect.fill.solid()
    rect.fill.fore_color.rgb = RGBColor(200, 200, 200)
    rect.line.fill.background()
    
    # Accent bar
    accent = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, Inches(0.12), prs.slide_height)
    accent.fill.solid()
    accent.fill.fore_color.rgb = TEAL
    accent.line.fill.background()
    
    # Title
    title_box = slide.shapes.add_textbox(Inches(0.4), Inches(0.3), Inches(12), Inches(0.8))
    tf = title_box.text_frame
    p = tf.paragraphs[0]
    p.text = title
    p.font.size = Pt(38)
    p.font.bold = True
    p.font.color.rgb = DARK_BLUE
    
    # Left column header icon (circle)
    left_icon = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(0.6), Inches(1.2), Inches(0.5), Inches(0.5))
    left_icon.fill.solid()
    left_icon.fill.fore_color.rgb = TEAL
    left_icon.line.fill.background()
    
    # Left column title
    left_title_box = slide.shapes.add_textbox(Inches(1.2), Inches(1.2), Inches(4.5), Inches(0.6))
    tf = left_title_box.text_frame
    p = tf.paragraphs[0]
    p.text = left_title
    p.font.size = Pt(24)
    p.font.bold = True
    p.font.color.rgb = TEAL
    
    # Left column content
    left_box = slide.shapes.add_textbox(Inches(0.6), Inches(1.9), Inches(5.5), Inches(4.5))
    tf = left_box.text_frame
    tf.word_wrap = True
    for i, point in enumerate(left_points):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = f"✓ {point}"
        p.font.size = Pt(18)
        p.font.color.rgb = DARK_GRAY
        p.space_after = Pt(10)
    
    # Right column header icon
    right_icon = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(6.8), Inches(1.2), Inches(0.5), Inches(0.5))
    right_icon.fill.solid()
    right_icon.fill.fore_color.rgb = ORANGE
    right_icon.line.fill.background()
    
    # Right column title
    right_title_box = slide.shapes.add_textbox(Inches(7.4), Inches(1.2), Inches(4.5), Inches(0.6))
    tf = right_title_box.text_frame
    p = tf.paragraphs[0]
    p.text = right_title
    p.font.size = Pt(24)
    p.font.bold = True
    p.font.color.rgb = ORANGE
    
    # Right column content
    right_box = slide.shapes.add_textbox(Inches(6.8), Inches(1.9), Inches(5.5), Inches(4.5))
    tf = right_box.text_frame
    tf.word_wrap = True
    for i, point in enumerate(right_points):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = f"✓ {point}"
        p.font.size = Pt(18)
        p.font.color.rgb = DARK_GRAY
        p.space_after = Pt(10)
    
    return slide


# ============ CREATE SLIDES ============

# Slide 1: Title with background image
add_image_slide(
    prs,
    ASSETS_DIR / "slide_title_bg_1767554638331.png",
    "Meta-Compliance Audit Agent",
    "AI-Powered Multi-Framework Compliance Automation"
)

# Slide 2: Problem with graphic
add_split_slide(
    prs,
    "The Problem",
    [
        "7+ compliance frameworks to manage",
        "Manual audits: $50K-$500K annually",
        "Average violation fine: $4.24M",
        "80% fail initial audits",
        "Weeks of document review"
    ],
    ASSETS_DIR / "slide_problem_1767554658317.png",
    image_right=True,
    accent_color=RGBColor(220, 53, 69)
)

# Slide 3: Solution with graphic
add_split_slide(
    prs,
    "Our Solution",
    [
        "AI-powered multi-agent system",
        "Upload docs → Instant analysis",
        "7+ specialized compliance agents",
        "Vision AI for image analysis",
        "RAG-powered knowledge base",
        "Annotated violation reports"
    ],
    ASSETS_DIR / "slide_solution_1767554674401.png",
    image_right=True,
    accent_color=GREEN
)

# Slide 4: How It Works with process graphic
add_split_slide(
    prs,
    "How It Works",
    [
        "1. UPLOAD documents",
        "2. PARSE text, tables & images",
        "3. ROUTE to frameworks",
        "4. ANALYZE with AI agents",
        "5. VALIDATE quality",
        "6. GENERATE reports"
    ],
    ASSETS_DIR / "slide_how_it_works_1767554712668.png",
    image_right=True,
    accent_color=LIGHT_BLUE
)

# Slide 5: Technology Stack with graphic
add_split_slide(
    prs,
    "Technology Stack",
    [
        "NVIDIA Llama 3.1 70B (LLM)",
        "Google Gemini Vision (VLM)",
        "ChromaDB (RAG Vector Store)",
        "LangChain Framework",
        "Python + Streamlit UI",
        "Multi-Agent Architecture"
    ],
    ASSETS_DIR / "slide_tech_stack_1767554752208.png",
    image_right=True,
    accent_color=TEAL
)

# Slide 6: Supported Frameworks
add_content_slide(
    prs,
    "Supported Compliance Frameworks",
    [
        "HIPAA - Healthcare data protection",
        "GDPR - EU data privacy regulations",
        "OSHA - Workplace safety standards",
        "PCI-DSS - Payment card security",
        "ISO 27001 - Information security management",
        "NIST CSF - Cybersecurity framework",
        "Airworthiness - FAA, DGCA, EASA, CAA aviation"
    ],
    accent_color=TEAL
)

# Slide 7: Key Features
add_two_column_slide(
    prs,
    "Key Features",
    "Intelligence",
    [
        "Multi-framework detection",
        "Context-aware analysis",
        "Visual document inspection",
        "Evidence-based findings",
        "Confidence scoring"
    ],
    "Automation",
    [
        "One-click audit initiation",
        "Automated report generation",
        "PDF annotation highlighting",
        "Remediation suggestions",
        "Batch document processing"
    ]
)

# Slide 8: Market Opportunity with graphic
add_split_slide(
    prs,
    "Market Opportunity",
    [
        "Global GRC: $64B by 2028",
        "12% CAGR growth",
        "Compliance automation: $15B TAM",
        "Target: 500-10K employees",
        "60% budget on manual work"
    ],
    ASSETS_DIR / "slide_market_1767554730454.png",
    image_right=True,
    accent_color=ORANGE
)

# Slide 9: Business Model
add_content_slide(
    prs,
    "Business Model",
    [
        "SaaS subscription: $499-$2,999/month",
        "Per-audit pricing for SMBs",
        "Enterprise licensing available",
        "Partner channel with audit firms",
        "Professional services for custom frameworks"
    ],
    accent_color=GREEN
)

# Slide 10: Competitive Advantage
add_content_slide(
    prs,
    "Competitive Advantage",
    [
        "Multi-framework in ONE platform",
        "Vision AI for document images (unique)",
        "RAG keeps up with regulation changes",
        "Open architecture for new frameworks",
        "10x faster, 5x cheaper than consultants"
    ],
    accent_color=TEAL
)

# Slide 11: Roadmap
add_two_column_slide(
    prs,
    "Product Roadmap",
    "2025",
    [
        "Launch 7 core frameworks",
        "VLM integration complete",
        "Enterprise pilot programs",
        "API marketplace launch"
    ],
    "2026",
    [
        "50+ compliance frameworks",
        "Continuous monitoring mode",
        "Integration marketplace",
        "Global expansion"
    ]
)

# Slide 12: Team (placeholder)
add_content_slide(
    prs,
    "The Team",
    [
        "[Founder Name] - CEO, [X] years in compliance/GRC",
        "[Co-founder Name] - CTO, AI/ML expertise",
        "[Advisor] - Industry expert from [Company]",
        "Seeking: Sales lead, Enterprise partnerships"
    ],
    accent_color=DARK_BLUE
)

# Slide 13: The Ask
add_image_slide(
    prs,
    ASSETS_DIR / "slide_title_bg_1767554638331.png",
    "The Ask",
    "Seed Round: $2M | 18-month runway | 10x growth"
)

# Slide 14: Thank You
add_image_slide(
    prs,
    ASSETS_DIR / "slide_title_bg_1767554638331.png",
    "Thank You",
    "contact@example.com | www.example.com"
)

# Save presentation
output_path = ASSETS_DIR / "startup_pitch_v2.pptx"
prs.save(str(output_path))
print(f"Enhanced presentation saved to: {output_path}")
