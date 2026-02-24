"""
VLM Analyzer - Vision Language Model integration using Gemini Pro Vision.
Analyzes images extracted from documents for compliance-related issues.
"""
import base64
import io
import logging
from typing import Any, Dict, List, Optional, Tuple
from dataclasses import dataclass
from pathlib import Path

try:
    import google.generativeai as genai
    from PIL import Image
    GEMINI_AVAILABLE = True
except ImportError:
    GEMINI_AVAILABLE = False
    genai = None
    Image = None

import sys
sys.path.append('..')
from config import GEMINI_API_KEY, GEMINI_MODEL

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class ImageAnalysisResult:
    """Result of VLM image analysis."""
    description: str
    detected_issues: List[str]
    severity: str  # NONE, LOW, MEDIUM, HIGH, CRITICAL
    confidence: float
    analysis_type: str  # general, aviation, document
    raw_response: str
    defect_points: List[Tuple[float, float]] = None  # (x%, y%) coordinates for SAM
    
    def __post_init__(self):
        if self.defect_points is None:
            self.defect_points = []


class VLMAnalyzer:
    """Vision Language Model analyzer using Google Gemini."""
    
    # Aviation-specific analysis prompts - optimized for SAM segmentation
    AVIATION_PROMPT = """You are an expert aviation inspector analyzing images for Airworthiness Directive compliance.
    
CAREFULLY analyze every pixel of this image for defects. Look for:
1. **Cracks**: Hairline cracks, stress fractures, fatigue cracks (often emanate from holes/rivets)
2. **Corrosion**: Surface oxidation, pitting, exfoliation, discoloration, rust spots
3. **Structural Damage**: Dents, deformation, buckling, missing material
4. **Wear**: Erosion, fretting, scratches, abrasion marks
5. **Surface Issues**: Paint peeling, contamination, FOD damage

For EACH defect found, you MUST provide PRECISE LOCATION data for segmentation.

**RESPONSE FORMAT (follow exactly):**

DESCRIPTION: [Detailed description of the component and its condition]

DEFECTS:
- DEFECT_1:
  TYPE: [crack/corrosion/dent/wear/other]
  LOCATION_DESC: [e.g., "crack extending from center hole toward right edge"]
  BOUNDING_BOX: [x1%, y1%, x2%, y2%] (top-left and bottom-right corners as percentages)
  EDGE_POINTS: [(x1%, y1%), (x2%, y2%), (x3%, y3%), ...] (3-5 points along defect boundary)
  CENTER_POINT: (x%, y%)
  
- DEFECT_2:
  ... (repeat for each defect)

SEVERITY: [CRITICAL/HIGH/MEDIUM/LOW/NONE]
CONFIDENCE: [0.0-1.0]
RECOMMENDATION: [Required action]

**IMPORTANT COORDINATE GUIDELINES:**
- All coordinates are PERCENTAGES (0-100) from TOP-LEFT corner
- X increases left-to-right, Y increases top-to-bottom
- For cracks: provide points along the crack path
- For corrosion: provide points around the corroded area perimeter
- Be PRECISE - SAM segmentation quality depends on accurate coordinates

If NO defects found, respond with:
DESCRIPTION: [what you see]
DEFECTS: NONE
SEVERITY: NONE
CONFIDENCE: [0.0-1.0]
RECOMMENDATION: No action required"""

    DOCUMENT_PROMPT = """Analyze this document image/diagram and extract relevant information.
    
Focus on:
1. Any technical diagrams, schematics, or charts
2. Text content that may be relevant to compliance
3. Tables or data that should be captured
4. Signatures, stamps, or approval marks
5. Dates and reference numbers

Provide your response in this format:
DESCRIPTION: [What type of document/diagram this is]
KEY_CONTENT: [Important information extracted]
COMPLIANCE_RELEVANT: [Any compliance-related elements found]
QUALITY: [GOOD/POOR/UNREADABLE - document quality assessment]"""

    GENERAL_PROMPT = """Analyze this image and describe what you see.
    
Focus on:
1. Main subject/content of the image
2. Any text visible
3. Notable features or conditions
4. Any issues or concerns visible

Provide a detailed description."""

    # Framework-specific compliance prompts
    FRAMEWORK_PROMPTS = {
        "OSHA": """You are an OSHA workplace safety inspector analyzing this image for violations.

Carefully examine for:
1. **PPE Violations**: Missing hard hats, safety glasses, gloves, high-visibility vests, steel-toe boots
2. **Fall Hazards**: Unguarded edges, missing guardrails, improper ladder use, missing harnesses
3. **Electrical Hazards**: Exposed wiring, overloaded outlets, missing covers, wet areas near electrical
4. **Fire Safety**: Blocked exits, missing extinguishers, improper storage of flammables
5. **Housekeeping**: Cluttered walkways, spills, trip hazards, improper waste disposal
6. **Machine Guarding**: Missing guards, exposed moving parts, lockout/tagout issues
7. **Chemical Hazards**: Missing labels, improper storage, no MSDS visible

For EACH violation found:
DESCRIPTION: [What you see]
VIOLATIONS:
- VIOLATION_1: [Specific OSHA violation with regulation reference if known]
  LOCATION: [Where in the image]
  SEVERITY: [CRITICAL/HIGH/MEDIUM/LOW]
- VIOLATION_2: ...

If no violations: VIOLATIONS: NONE
CONFIDENCE: [0.0-1.0]""",

        "HIPAA": """You are a HIPAA compliance auditor analyzing this image for PHI exposure.

Carefully examine for:
1. **Visible Patient Information**: Names, DOB, addresses on screens/papers
2. **Medical Records**: Charts, test results, prescriptions visible
3. **Computer Screens**: EMR systems showing patient data
4. **Unsecured Documents**: Papers on desks, in trash, visible to public
5. **Identifier Exposure**: SSN, MRN, insurance numbers visible
6. **Improper Display**: Patient boards, whiteboards with PHI
7. **Device Security**: Unattended logged-in computers

For EACH violation found:
DESCRIPTION: [What you see]
VIOLATIONS:
- VIOLATION_1: [HIPAA section violated - e.g., §164.502 PHI Disclosure]
  EVIDENCE: [What PHI is visible]
  SEVERITY: [CRITICAL/HIGH/MEDIUM/LOW]
- VIOLATION_2: ...

If no violations: VIOLATIONS: NONE
CONFIDENCE: [0.0-1.0]""",

        "PCI-DSS": """You are a PCI-DSS auditor analyzing this image for payment card security violations.

Carefully examine for:
1. **Card Data Exposure**: Visible credit card numbers, CVV codes
2. **Written Card Data**: Cards numbers on paper, receipts with full PAN
3. **POS Security**: Tampered terminals, skimmers, unsecured devices
4. **Screen Display**: Card numbers visible on monitors
5. **Improper Storage**: Card data in unsecured locations
6. **Physical Security**: Unsecured areas where card data processed

For EACH violation found:
DESCRIPTION: [What you see]
VIOLATIONS:
- VIOLATION_1: [PCI-DSS requirement violated - e.g., Req 3.4 PAN protection]
  EVIDENCE: [What card data is visible]
  SEVERITY: [CRITICAL/HIGH/MEDIUM/LOW]
- VIOLATION_2: ...

If no violations: VIOLATIONS: NONE
CONFIDENCE: [0.0-1.0]""",

        "GDPR": """You are a GDPR data protection auditor analyzing this image for privacy violations.

Carefully examine for:
1. **Personal Data Exposure**: Names, emails, addresses visible
2. **Sensitive Data**: Health info, religious beliefs, political views visible
3. **Consent Issues**: Data collection without visible consent mechanisms
4. **Unsecured Processing**: Personal data visible in public areas
5. **Screen Display**: Personal data on unattended screens
6. **Document Security**: Personal data in unsecured documents

For EACH violation found:
DESCRIPTION: [What you see]
VIOLATIONS:
- VIOLATION_1: [GDPR Article violated - e.g., Article 5 Data Protection Principles]
  EVIDENCE: [What personal data is visible]
  SEVERITY: [CRITICAL/HIGH/MEDIUM/LOW]
- VIOLATION_2: ...

If no violations: VIOLATIONS: NONE
CONFIDENCE: [0.0-1.0]""",

        "AIRWORTHINESS": None,  # Uses AVIATION_PROMPT
    }
    
    @classmethod
    def get_compliance_prompt(cls, framework: str) -> str:
        """Get VLM prompt for a specific compliance framework.
        
        For unknown frameworks, generates a dynamic prompt.
        """
        framework_upper = framework.upper().strip()
        
        # Check for known frameworks
        if framework_upper in cls.FRAMEWORK_PROMPTS:
            prompt = cls.FRAMEWORK_PROMPTS[framework_upper]
            if prompt is None and framework_upper == "AIRWORTHINESS":
                return cls.AVIATION_PROMPT
            return prompt
        
        # Dynamic prompt for unknown frameworks
        return f"""You are a {framework} compliance auditor analyzing this image for violations.

Carefully examine this image for any issues that may violate {framework} regulations or standards.

Look for:
1. Safety hazards or non-compliance visible in the image
2. Documentation or labeling issues
3. Physical conditions that violate standards
4. Any visible text that indicates non-compliance
5. Equipment or conditions not meeting requirements

For EACH violation found:
DESCRIPTION: [What you see]
VIOLATIONS:
- VIOLATION_1: [Specific {framework} violation if known]
  LOCATION: [Where in the image]
  SEVERITY: [CRITICAL/HIGH/MEDIUM/LOW]
- VIOLATION_2: ...

If no violations found: VIOLATIONS: NONE
CONFIDENCE: [0.0-1.0]
RECOMMENDATION: [Required action if any]"""

    # Fallback model names to try if primary fails
    FALLBACK_MODELS = [
        "gemini-1.5-flash-latest",
        "gemini-1.5-flash",
        "gemini-1.5-pro-latest", 
        "gemini-1.5-pro",
        "gemini-pro-vision",
        "gemini-pro",
    ]

    def __init__(self, api_key: str = None, model: str = None):
        """Initialize the VLM analyzer with Gemini."""
        self.api_key = api_key or GEMINI_API_KEY
        self.model_name = model or GEMINI_MODEL
        self.model = None
        
        if not GEMINI_AVAILABLE:
            logger.warning("google-generativeai not installed. VLM features will be unavailable.")
            return
        
        if not self.api_key:
            logger.warning("GEMINI_API_KEY not provided. VLM features will be unavailable.")
            return
        
        try:
            genai.configure(api_key=self.api_key)
            
            # Try to initialize with the configured model, then fallbacks
            models_to_try = [self.model_name] + [m for m in self.FALLBACK_MODELS if m != self.model_name]
            
            for model_name in models_to_try:
                try:
                    self.model = genai.GenerativeModel(model_name)
                    # Test the model with a simple request to verify it works
                    # (We skip the test here to avoid API calls during init)
                    self.model_name = model_name
                    logger.info(f"VLM Analyzer initialized with model: {model_name}")
                    break
                except Exception as model_error:
                    logger.warning(f"Model {model_name} failed: {model_error}")
                    continue
            
            if self.model is None:
                logger.error("Failed to initialize any Gemini model")
                
        except Exception as e:
            logger.error(f"Failed to initialize Gemini: {e}")
            self.model = None
    
    @property
    def is_available(self) -> bool:
        """Check if VLM is available for use."""
        return self.model is not None
    
    def _prepare_image(self, image_data: bytes) -> Optional[Any]:
        """Prepare image for Gemini API."""
        if not GEMINI_AVAILABLE:
            return None
        
        try:
            # Open with PIL to validate and potentially convert
            img = Image.open(io.BytesIO(image_data))
            
            # Convert to RGB if necessary (Gemini works best with RGB)
            if img.mode in ('RGBA', 'LA', 'P'):
                img = img.convert('RGB')
            
            # Resize if too large (Gemini has limits)
            max_size = 4096
            if max(img.size) > max_size:
                ratio = max_size / max(img.size)
                new_size = tuple(int(dim * ratio) for dim in img.size)
                img = img.resize(new_size, Image.LANCZOS)
            
            # Convert back to bytes
            buffer = io.BytesIO()
            img.save(buffer, format='JPEG', quality=85)
            buffer.seek(0)
            
            return Image.open(buffer)
        except Exception as e:
            logger.error(f"Error preparing image: {e}")
            return None
    
    def _parse_aviation_response(self, response: str) -> ImageAnalysisResult:
        """Parse aviation analysis response into structured result with detailed defect info."""
        import re
        
        description = ""
        issues = []
        severity = "NONE"
        confidence = 0.5
        defect_points = []
        
        # Extract description
        desc_match = re.search(r'DESCRIPTION:\s*(.+?)(?=\n(?:DEFECTS|SEVERITY|$))', response, re.DOTALL)
        if desc_match:
            description = desc_match.group(1).strip()
        
        # Extract severity
        sev_match = re.search(r'SEVERITY:\s*(CRITICAL|HIGH|MEDIUM|LOW|NONE)', response, re.IGNORECASE)
        if sev_match:
            severity = sev_match.group(1).upper()
        
        # Extract confidence
        conf_match = re.search(r'CONFIDENCE:\s*([\d.]+)', response)
        if conf_match:
            try:
                confidence = float(conf_match.group(1))
                confidence = max(0.0, min(1.0, confidence))
            except ValueError:
                confidence = 0.5
        
        # Check if defects found
        if 'DEFECTS: NONE' in response.upper() or 'DEFECTS:\nNONE' in response.upper():
            return ImageAnalysisResult(
                description=description or "No defects found",
                detected_issues=[],
                severity="NONE",
                confidence=confidence,
                analysis_type="aviation",
                raw_response=response,
                defect_points=[]
            )
        
        # Parse each defect block
        defect_pattern = r'DEFECT_\d+:.*?(?=DEFECT_\d+:|SEVERITY:|$)'
        defect_blocks = re.findall(defect_pattern, response, re.DOTALL | re.IGNORECASE)
        
        for block in defect_blocks:
            # Extract defect type
            type_match = re.search(r'TYPE:\s*(\w+)', block, re.IGNORECASE)
            if type_match:
                issues.append(type_match.group(1))
            
            # Extract location description
            loc_match = re.search(r'LOCATION_DESC:\s*(.+?)(?=\n|$)', block, re.IGNORECASE)
            if loc_match:
                issues.append(loc_match.group(1).strip())
            
            # Extract edge points (preferred for SAM - multiple points along boundary)
            edge_match = re.search(r'EDGE_POINTS:\s*\[?\s*((?:\([^)]+\)\s*,?\s*)+)\]?', block, re.IGNORECASE)
            if edge_match:
                point_matches = re.findall(r'\(\s*([\d.]+)\s*[,%]\s*([\d.]+)\s*%?\s*\)', edge_match.group(1))
                for x, y in point_matches:
                    defect_points.append((float(x), float(y)))
            
            # Also extract center point as backup
            center_match = re.search(r'CENTER_POINT:\s*\(\s*([\d.]+)\s*[,%]\s*([\d.]+)', block, re.IGNORECASE)
            if center_match:
                x, y = center_match.groups()
                # Add center point if no edge points found
                if not edge_match:
                    defect_points.append((float(x), float(y)))
            
            # Extract bounding box corners as additional points
            bbox_match = re.search(r'BOUNDING_BOX:\s*\[?\s*([\d.]+)[,%\s]+([\d.]+)[,%\s]+([\d.]+)[,%\s]+([\d.]+)', block, re.IGNORECASE)
            if bbox_match:
                x1, y1, x2, y2 = [float(v) for v in bbox_match.groups()]
                # Add corner points for better SAM coverage
                if not edge_match:  # Only if no edge points
                    defect_points.extend([
                        (x1, y1), (x2, y1), (x2, y2), (x1, y2),  # corners
                        ((x1+x2)/2, (y1+y2)/2)  # center
                    ])
        
        # Fallback: try old format parsing if no defects found
        if not defect_points and not issues:
            # Try DEFECT_POINTS format
            points_match = re.search(r'DEFECT_POINTS:\s*(.+?)(?=\n|$)', response)
            if points_match and 'NONE' not in points_match.group(1).upper():
                point_matches = re.findall(r'\(\s*([\d.]+)\s*,\s*([\d.]+)\s*\)', points_match.group(1))
                for x, y in point_matches:
                    defect_points.append((float(x), float(y)))
            
            # Try ISSUES_FOUND format
            issues_match = re.search(r'ISSUES_FOUND:\s*(.+?)(?=\n(?:DEFECT|SEVERITY|$))', response, re.DOTALL)
            if issues_match and 'NONE' not in issues_match.group(1).upper():
                issues = [i.strip().lstrip('- ') for i in issues_match.group(1).strip().split('\n') if i.strip()]
        
        return ImageAnalysisResult(
            description=description or "Aviation component analysis",
            detected_issues=issues[:5],  # Limit to top 5
            severity=severity,
            confidence=confidence,
            analysis_type="aviation",
            raw_response=response,
            defect_points=defect_points
        )
    
    def analyze_image(
        self, 
        image_data: bytes, 
        prompt: str = None,
        analysis_type: str = "general"
    ) -> Optional[ImageAnalysisResult]:
        """
        Analyze an image using Gemini Vision.
        
        Args:
            image_data: Raw image bytes
            prompt: Custom analysis prompt (optional)
            analysis_type: Type of analysis (general, aviation, document)
            
        Returns:
            ImageAnalysisResult or None if analysis fails
        """
        if not self.is_available:
            logger.warning("VLM not available for image analysis")
            return None
        
        img = self._prepare_image(image_data)
        if img is None:
            return None
        
        # Select appropriate prompt
        if prompt:
            use_prompt = prompt
        elif analysis_type == "aviation":
            use_prompt = self.AVIATION_PROMPT
        elif analysis_type == "document":
            use_prompt = self.DOCUMENT_PROMPT
        else:
            use_prompt = self.GENERAL_PROMPT
        
        # Try with current model, fall back to alternatives on 404
        models_to_try = [self.model_name] + [m for m in self.FALLBACK_MODELS if m != self.model_name]
        last_error = None
        
        for model_name in models_to_try:
            try:
                # Switch model if not the current one
                if model_name != self.model_name:
                    logger.info(f"Trying fallback model: {model_name}")
                    self.model = genai.GenerativeModel(model_name)
                    self.model_name = model_name
                
                response = self.model.generate_content([use_prompt, img])
                response_text = response.text
                
                if analysis_type == "aviation":
                    return self._parse_aviation_response(response_text)
                else:
                    return ImageAnalysisResult(
                        description=response_text,
                        detected_issues=[],
                        severity="NONE",
                        confidence=0.7,
                        analysis_type=analysis_type,
                        raw_response=response_text
                    )
                    
            except Exception as e:
                error_str = str(e)
                last_error = e
                # Check if it's a 404 model not found error - try next model
                if "404" in error_str or "not found" in error_str.lower():
                    logger.warning(f"Model {model_name} not found, trying fallback...")
                    continue
                else:
                    # Other errors - don't retry
                    logger.error(f"Error analyzing image with VLM: {e}")
                    return None
        
        logger.error(f"All VLM models failed. Last error: {last_error}")
        return None
    
    def analyze_aviation_image(self, image_data: bytes) -> Optional[ImageAnalysisResult]:
        """
        Analyze an aviation/aircraft image for airworthiness issues.
        
        Args:
            image_data: Raw image bytes
            
        Returns:
            ImageAnalysisResult with aviation-specific analysis
        """
        return self.analyze_image(image_data, analysis_type="aviation")
    
    def analyze_document_image(self, image_data: bytes) -> Optional[ImageAnalysisResult]:
        """
        Analyze a document/diagram image.
        
        Args:
            image_data: Raw image bytes
            
        Returns:
            ImageAnalysisResult with document analysis
        """
        return self.analyze_image(image_data, analysis_type="document")
    
    def batch_analyze(
        self, 
        images: List[Tuple[bytes, str]], 
        analysis_type: str = "general"
    ) -> List[Optional[ImageAnalysisResult]]:
        """
        Analyze multiple images.
        
        Args:
            images: List of (image_bytes, image_id) tuples
            analysis_type: Type of analysis to perform
            
        Returns:
            List of ImageAnalysisResult (None for failed analyses)
        """
        results = []
        for image_data, image_id in images:
            logger.info(f"Analyzing image: {image_id}")
            result = self.analyze_image(image_data, analysis_type=analysis_type)
            results.append(result)
        return results
    
    def analyze_compliance_image(
        self, 
        image_data: bytes, 
        framework: str
    ) -> Optional[ImageAnalysisResult]:
        """
        Analyze an image for compliance violations specific to a framework.
        
        Args:
            image_data: Raw image bytes
            framework: Compliance framework name (HIPAA, OSHA, GDPR, etc.)
            
        Returns:
            ImageAnalysisResult with framework-specific analysis
        """
        if not self.is_available:
            logger.warning("VLM not available for compliance image analysis")
            return None
        
        # Get framework-specific prompt
        prompt = self.get_compliance_prompt(framework)
        
        # Analyze image
        result = self.analyze_image(image_data, prompt=prompt, analysis_type="compliance")
        
        if result:
            # Parse compliance-specific violations
            result = self._parse_compliance_response(result.raw_response, framework)
        
        return result
    
    def _parse_compliance_response(self, response: str, framework: str) -> ImageAnalysisResult:
        """Parse compliance analysis response into structured result."""
        import re
        
        description = ""
        violations = []
        severity = "NONE"
        confidence = 0.5
        
        # Extract description
        desc_match = re.search(r'DESCRIPTION:\s*(.+?)(?=\n(?:VIOLATIONS|SEVERITY|$))', response, re.DOTALL)
        if desc_match:
            description = desc_match.group(1).strip()
        
        # Extract confidence
        conf_match = re.search(r'CONFIDENCE:\s*([\d.]+)', response)
        if conf_match:
            try:
                confidence = float(conf_match.group(1))
                confidence = max(0.0, min(1.0, confidence))
            except ValueError:
                confidence = 0.5
        
        # Check if no violations
        if 'VIOLATIONS: NONE' in response.upper() or 'VIOLATIONS:\nNONE' in response.upper():
            return ImageAnalysisResult(
                description=description or "No violations found in image",
                detected_issues=[],
                severity="NONE",
                confidence=confidence,
                analysis_type="compliance",
                raw_response=response,
                defect_points=[]
            )
        
        # Parse violations
        violation_pattern = r'VIOLATION_\d+:\s*(.+?)(?=VIOLATION_\d+:|CONFIDENCE:|$)'
        violation_blocks = re.findall(violation_pattern, response, re.DOTALL | re.IGNORECASE)
        
        highest_severity = "NONE"
        severity_order = {"CRITICAL": 4, "HIGH": 3, "MEDIUM": 2, "LOW": 1, "NONE": 0}
        
        for block in violation_blocks:
            # Extract violation text
            violation_text = block.strip()
            if violation_text:
                violations.append(violation_text[:200])  # Limit length
            
            # Extract severity from block
            sev_match = re.search(r'SEVERITY:\s*(CRITICAL|HIGH|MEDIUM|LOW)', block, re.IGNORECASE)
            if sev_match:
                block_severity = sev_match.group(1).upper()
                if severity_order.get(block_severity, 0) > severity_order.get(highest_severity, 0):
                    highest_severity = block_severity
        
        return ImageAnalysisResult(
            description=description or f"{framework} compliance image analysis",
            detected_issues=violations[:5],  # Limit to 5
            severity=highest_severity,
            confidence=confidence,
            analysis_type="compliance",
            raw_response=response,
            defect_points=[]
        )

