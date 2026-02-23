"""
Airworthiness Directives Compliance Agent
Handles FAA, DGCA, EASA, and CAA airworthiness regulations.
Now with ChromaDB RAG integration for enhanced context retrieval.
"""
import re
from typing import Any, Dict, List, Optional

from .base_compliance import BaseComplianceAgent, Severity

# Import VLM analyzer for image-based inspection
import sys
sys.path.append('..')
try:
    from agents.vlm_analyzer import VLMAnalyzer, ImageAnalysisResult
    VLM_AVAILABLE = True
except ImportError:
    VLM_AVAILABLE = False
    VLMAnalyzer = None

# Import RAG knowledge base
try:
    from rag.knowledge_base import KnowledgeBase
    RAG_AVAILABLE = True
except ImportError:
    RAG_AVAILABLE = False
    KnowledgeBase = None


class AirworthinessAgent(BaseComplianceAgent):
    """Agent for Airworthiness Directives compliance checking."""
    
    FRAMEWORK_NAME = "AIRWORTHINESS"
    FRAMEWORK_FULL_NAME = "Airworthiness Directives (FAA/DGCA/EASA/CAA)"
    
    # Regulatory authorities
    AUTHORITIES = {
        "FAA": "Federal Aviation Administration (USA)",
        "DGCA": "Directorate General of Civil Aviation (India)",
        "EASA": "European Union Aviation Safety Agency",
        "CAA": "Civil Aviation Authority (UK)",
    }
    
    @property
    def sections(self) -> Dict[str, str]:
        return {
            # FAA Regulations
            "14 CFR 39": "Airworthiness Directives",
            "14 CFR 43": "Maintenance, Preventive Maintenance, Rebuilding, and Alteration",
            "14 CFR 91.403": "General Maintenance Requirements",
            "14 CFR 91.409": "Inspections",
            "14 CFR 91.417": "Maintenance Records",
            # EASA Regulations
            "Part-M": "Continuing Airworthiness Requirements",
            "Part-145": "Approved Maintenance Organisation",
            "Part-66": "Certifying Staff",
            # DGCA (India) - CAR references
            "CAR Section 2": "Airworthiness",
            "CAR Series M": "Continuing Airworthiness",
            # General
            "AD Compliance": "Airworthiness Directive Compliance",
            "TC/STC": "Type Certificate / Supplemental Type Certificate",
        }
    
    @property
    def check_prompts(self) -> Dict[str, str]:
        return {
            "ad_compliance": "Check for AD compliance documentation",
            "inspection": "Verify inspection schedules and records",
            "maintenance": "Check maintenance documentation",
            "structural": "Analyze structural integrity concerns",
        }
    
    # Keywords for different aviation components
    COMPONENT_KEYWORDS = {
        "wing": ["wing", "aileron", "flap", "slat", "winglet", "wing tip", "spar", "rib"],
        "fuselage": ["fuselage", "cabin", "cockpit", "pressure vessel", "bulkhead", "frame"],
        "empennage": ["tail", "horizontal stabilizer", "vertical stabilizer", "rudder", "elevator"],
        "landing_gear": ["landing gear", "wheel", "brake", "strut", "tire", "gear door"],
        "engine": ["engine", "nacelle", "cowling", "turbine", "compressor", "thrust reverser"],
        "propeller": ["propeller", "prop", "blade", "spinner", "hub"],
        "avionics": ["avionics", "transponder", "radio", "navigation", "autopilot", "fms"],
        "flight_controls": ["control surface", "cable", "pushrod", "actuator", "servo"],
    }
    
    # Damage/defect keywords
    DAMAGE_KEYWORDS = [
        "crack", "corrosion", "dent", "deformation", "fatigue",
        "wear", "erosion", "disbond", "delamination", "damage",
        "leak", "failure", "malfunction", "defect", "discrepancy",
        "broken", "bent", "missing", "loose", "worn"
    ]
    
    # Required documentation keywords
    REQUIRED_DOCS = {
        "ad_log": ["ad log", "airworthiness directive log", "ad status", "ad compliance list"],
        "maintenance_log": ["maintenance log", "maintenance record", "work order", "task card"],
        "inspection_record": ["inspection record", "inspection report", "inspection certificate"],
        "component_log": ["component log", "part history", "component record", "time since overhaul"],
        "flight_log": ["flight log", "journey log", "aircraft log", "technical log"],
    }
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        
        # Initialize RAG knowledge base for airworthiness regulations
        self.kb = None
        if RAG_AVAILABLE:
            try:
                self.kb = KnowledgeBase()
                self.kb.load_knowledge_base("airworthiness")
                self.log("Loaded airworthiness knowledge base")
            except Exception as e:
                self.log(f"Could not load knowledge base: {e}", "warning")
                self.kb = None
        
        # Initialize VLM for image analysis
        self.vlm = None
        if VLM_AVAILABLE:
            try:
                self.vlm = VLMAnalyzer()
                if not self.vlm.is_available:
                    self.vlm = None
                    self.log("VLM not available - image analysis disabled", "warning")
            except Exception as e:
                self.log(f"Failed to initialize VLM: {e}", "warning")
                self.vlm = None
    
    def _get_rag_context(self, query: str, k: int = 5) -> str:
        """
        Get relevant context from the airworthiness knowledge base.
        
        Args:
            query: The query to search for
            k: Number of results to return
            
        Returns:
            Combined context string from relevant documents
        """
        if not self.kb:
            return ""
        
        try:
            results = self.kb.query("airworthiness", query, k=k)
            if results:
                context_parts = [r["content"] for r in results]
                return "\n\n".join(context_parts)
        except Exception as e:
            self.log(f"RAG query error: {e}", "warning")
        
        return ""
    
    def _rule_based_checks(self, content: str, documents: list):
        """Perform Airworthiness-specific rule-based checks."""
        content_lower = content.lower()
        
        # Check for aviation/aircraft context
        aviation_terms = ["aircraft", "airplane", "aviation", "flight", "airline", 
                         "airworthiness", "maintenance", "inspection"]
        has_aviation_context = any(term in content_lower for term in aviation_terms)
        
        if has_aviation_context:
            # Check AD compliance documentation
            self._check_ad_compliance(content_lower)
            
            # Check maintenance records
            self._check_maintenance_records(content_lower)
            
            # Check inspection requirements
            self._check_inspection_requirements(content_lower)
            
            # Check component tracking
            self._check_component_tracking(content_lower)
            
            # Check for structural damage mentions
            self._check_structural_issues(content_lower)
            
            # Check regulatory authority compliance
            self._check_regulatory_compliance(content_lower)
            
            # Analyze images if available
            self._analyze_document_images(documents)
    
    def _check_ad_compliance(self, content: str):
        """Check for Airworthiness Directive compliance documentation."""
        # Check if AD is mentioned
        ad_mentioned = "airworthiness directive" in content or " ad " in content or "ad-" in content
        
        if ad_mentioned:
            # Check for compliance status
            compliance_terms = ["complied", "compliance", "accomplished", "completed", "satisfied"]
            has_compliance_status = any(term in content for term in compliance_terms)
            
            if not has_compliance_status:
                self._add_violation(
                    section="14 CFR 39.7",
                    severity=Severity.HIGH,
                    title="Incomplete AD Compliance Documentation",
                    description="Per 14 CFR 39.7, no person may operate a product that does not meet the requirements of an applicable AD. The referenced AD lacks documented evidence of compliance status.",
                    evidence="Airworthiness Directive referenced without compliance status confirmation in audited documentation",
                    remedy="Quality Assurance Manager must verify and document AD compliance status per 14 CFR 39.7 within 5 business days. Include: AD number, compliance date, accomplishment method, and name/certificate of person performing work."
                )
            
            # Check for AD tracking log
            if not any(term in content for term in self.REQUIRED_DOCS["ad_log"]):
                self._add_violation(
                    section="14 CFR 91.417(a)(2)(v)",
                    severity=Severity.MEDIUM,
                    title="Missing AD Status Tracking Record",
                    description="Per 14 CFR 91.417(a)(2)(v), the owner/operator shall maintain records of the current status of applicable ADs including method of compliance. No AD tracking log or status list was identified.",
                    evidence="Audited documentation lacks reference to AD compliance status list or tracking log",
                    remedy="Maintenance Records Coordinator must establish and maintain current AD status list per 14 CFR 91.417(a)(2)(v) within 14 calendar days. Include all applicable ADs with compliance dates and methods."
                )
    
    def _check_maintenance_records(self, content: str):
        """Check for maintenance record compliance."""
        maintenance_terms = ["maintenance", "repair", "overhaul", "modification", "inspection"]
        has_maintenance_context = any(term in content for term in maintenance_terms)
        
        if has_maintenance_context:
            # Check for authorized personnel
            auth_terms = ["certified", "licensed", "authorized", "approved", "ia", "a&p", "ame", "lame"]
            if not any(term in content for term in auth_terms):
                self._add_violation(
                    section="14 CFR 43.3(a)",
                    severity=Severity.HIGH,
                    title="Certifying Personnel Credentials Not Documented",
                    description="Per 14 CFR 43.3(a), maintenance must be performed by persons authorized under 14 CFR Part 43, 65, or 145. Audited documentation does not identify credentials of person(s) performing maintenance.",
                    evidence="Maintenance activity documented without reference to certificated personnel (A&P, IA, AME, or LAME credentials)",
                    remedy="Director of Maintenance must verify and document credentials of all personnel performing maintenance per 14 CFR 43.3(a) within 7 business days. Include certificate type, number, and signature for each maintenance action."
                )
            
            # Check for work order or task card
            if not any(term in content for term in self.REQUIRED_DOCS["maintenance_log"]):
                self._add_violation(
                    section="14 CFR 43.9(a)(1-4)",
                    severity=Severity.MEDIUM,
                    title="Incomplete Maintenance Record Entry",
                    description="Per 14 CFR 43.9(a), maintenance records must include: (1) description of work, (2) completion date, (3) approval signature, and (4) certificate number. Reference to work order or task card documentation not found.",
                    evidence="Maintenance activity lacks proper work order or task card reference as required by 14 CFR 43.9",
                    remedy="Maintenance Records Coordinator must ensure all maintenance entries comply with 14 CFR 43.9(a)(1-4) requirements within 10 business days. Create work orders for all undocumented maintenance."
                )
    
    def _check_inspection_requirements(self, content: str):
        """Check for inspection requirement compliance."""
        inspection_terms = ["inspection", "annual", "100-hour", "progressive", "check"]
        has_inspection = any(term in content for term in inspection_terms)
        
        if has_inspection:
            # Check for inspection interval
            interval_terms = ["due", "next due", "interval", "hours", "cycles", "calendar"]
            if not any(term in content for term in interval_terms):
                self._add_violation(
                    section="14 CFR 91.409(a)(1)",
                    severity=Severity.MEDIUM,
                    title="Inspection Due Date/Interval Not Documented",
                    description="Per 14 CFR 91.409(a)(1), aircraft must have annual inspection within preceding 12 calendar months. Audited documentation lacks inspection due date or interval tracking.",
                    evidence="Inspection referenced without next due date, interval limit, or time remaining information",
                    remedy="Maintenance Planner must document current inspection status and next due date per 14 CFR 91.409(a)(1) within 5 business days. Include hours/cycles remaining if applicable."
                )
            
            # Check for discrepancy documentation
            if "found" in content or "noted" in content or "observed" in content:
                if "corrected" not in content and "deferred" not in content and "resolved" not in content:
                    self._add_violation(
                        section="14 CFR 91.403(a)",
                        severity=Severity.HIGH,
                        title="Inspection Discrepancy Resolution Not Documented",
                        description="Per 14 CFR 91.403(a), owner/operator is responsible for maintaining aircraft in airworthy condition. Inspection findings documented without corresponding resolution status.",
                        evidence="Inspection findings noted without documentation of corrective action, deferral, or grounding decision",
                        remedy="Director of Maintenance must document resolution status for all inspection findings per 14 CFR 91.403(a) within 48 hours. Each discrepancy requires: corrective action taken, MEL deferral reference, or aircraft grounding notice."
                    )
    
    def _check_component_tracking(self, content: str):
        """Check for life-limited component tracking."""
        component_terms = ["component", "part", "serial number", "p/n", "s/n", "tso", "pma"]
        has_component = any(term in content for term in component_terms)
        
        if has_component:
            # Check for time tracking
            time_terms = ["tsn", "tso", "csn", "cso", "time since", "cycles since", "total time"]
            if not any(term in content for term in time_terms):
                self._add_violation(
                    section="14 CFR 91.417(a)(2)(ii)",
                    severity=Severity.MEDIUM,
                    title="Life-Limited Component Time/Cycle Tracking Missing",
                    description="Per 14 CFR 91.417(a)(2)(ii), records must include total time in service of the airframe, engine, propeller, and rotor. Component referenced without required time/cycle tracking information.",
                    evidence="Component documentation lacks TSN (Time Since New), TSO (Time Since Overhaul), or CSN (Cycles Since New) data",
                    remedy="Parts Administrator must update component records with TSN/TSO/CSN data per 14 CFR 91.417(a)(2)(ii) within 10 business days. Verify life limit status against manufacturer requirements."
                )
    
    def _check_structural_issues(self, content: str):
        """Check for structural damage documentation."""
        has_damage = any(keyword in content for keyword in self.DAMAGE_KEYWORDS)
        
        if has_damage:
            # Determine which component is affected
            affected_components = []
            for component, keywords in self.COMPONENT_KEYWORDS.items():
                if any(kw in content for kw in keywords):
                    affected_components.append(component)
            
            # Check for damage assessment
            assessment_terms = ["srm", "structural repair manual", "damage tolerance", 
                              "ndt", "non-destructive", "evaluation", "assessment"]
            if not any(term in content for term in assessment_terms):
                severity = Severity.CRITICAL if any(c in ["wing", "fuselage", "empennage"] for c in affected_components) else Severity.HIGH
                component_str = ', '.join(affected_components) if affected_components else 'aircraft component'
                self._add_violation(
                    section="14 CFR 43.13(a)",
                    severity=severity,
                    title="Structural Damage Assessment Not Documented",
                    description=f"Per 14 CFR 43.13(a), repairs must be performed using methods, techniques, and practices acceptable to the Administrator. Damage to {component_str} documented without evidence of structural assessment per Structural Repair Manual (SRM) or engineering evaluation.",
                    evidence=f"Damage terminology identified ({', '.join([d for d in self.DAMAGE_KEYWORDS if d in content][:3])}) without corresponding structural assessment documentation",
                    remedy=f"Chief Inspector must initiate structural damage assessment per applicable SRM within 24 hours. If damage exceeds SRM limits, obtain DAH/DER engineering disposition before return to service. Ground aircraft until assessment complete."
                )
            
            # Check for repair approval
            if "repair" in content:
                approval_terms = ["approved", "dah", "dar", "der", "engineering order", "eo", "srm"]
                if not any(term in content for term in approval_terms):
                    self._add_violation(
                        section="14 CFR 43.13(b)",
                        severity=Severity.HIGH,
                        title="Repair Approval Documentation Insufficient",
                        description="Per 14 CFR 43.13(b), each person maintaining an aircraft shall use approved data for major repairs. Repair activity documented without reference to approved repair data or engineering authorization.",
                        evidence="Repair performed without documented reference to SRM, AC 43.13-1B, or DAH/DER engineering approval",
                        remedy="Director of Maintenance must verify repair approval per 14 CFR 43.13(b) within 3 business days. Document approved data source (SRM chapter/section, AC 43.13 reference, or DER approval number). Ground aircraft if approval cannot be verified."
                    )
    
    def _check_regulatory_compliance(self, content: str):
        """Check for regulatory authority requirements."""
        for authority, name in self.AUTHORITIES.items():
            if authority.lower() in content:
                # Authority-specific checks
                if authority == "FAA":
                    if "form 337" not in content and "major alteration" in content:
                        self._add_violation(
                            section="14 CFR 43.9",
                            severity=Severity.HIGH,
                            title="Missing FAA Form 337",
                            description="Major alteration documented without FAA Form 337 reference.",
                            evidence="Major alteration lacks Form 337",
                            remedy="Complete FAA Form 337 for all major repairs and alterations."
                        )
                
                elif authority == "EASA":
                    if "part-m" not in content and "continuing airworthiness" in content:
                        self._add_violation(
                            section="Part-M",
                            severity=Severity.MEDIUM,
                            title="Missing EASA Part-M Reference",
                            description="Continuing airworthiness mentioned without Part-M compliance documentation.",
                            evidence="EASA context lacks Part-M reference",
                            remedy="Ensure compliance with EASA Part-M continuing airworthiness requirements."
                        )
    
    def _analyze_document_images(self, documents: list):
        """Analyze images in documents using VLM."""
        if not self.vlm or not self.vlm.is_available:
            return
        
        for doc in documents:
            # Check if document has images
            images = getattr(doc, 'images', []) if hasattr(doc, 'images') else []
            
            for img in images:
                try:
                    image_bytes = img.get('bytes', b'') if isinstance(img, dict) else getattr(img, 'bytes', b'')
                    if not image_bytes:
                        continue
                    
                    # Analyze with VLM
                    result = self.vlm.analyze_aviation_image(image_bytes)
                    
                    if result and result.detected_issues:
                        # Map VLM severity to our severity
                        severity_map = {
                            "CRITICAL": Severity.CRITICAL,
                            "HIGH": Severity.HIGH,
                            "MEDIUM": Severity.MEDIUM,
                            "LOW": Severity.LOW,
                            "NONE": None
                        }
                        severity = severity_map.get(result.severity, Severity.MEDIUM)
                        
                        if severity:
                            self._add_violation(
                                section="Visual Inspection",
                                severity=severity,
                                title=f"VLM Detected Issue: {result.detected_issues[0][:50]}",
                                description=f"Visual analysis detected: {', '.join(result.detected_issues)}",
                                evidence=f"Image analysis: {result.description[:200]}",
                                remedy="Conduct physical inspection of identified area. Document findings and take corrective action as required."
                            )
                            
                except Exception as e:
                    self.log(f"Error analyzing image: {e}", "warning")
