"""
OSHA Compliance Agent - Occupational Safety and Health Administration
"""
import re
from typing import Any, Dict, List

from .base_compliance import BaseComplianceAgent, Severity


class OSHAAgent(BaseComplianceAgent):
    """Agent for OSHA compliance checking."""
    
    FRAMEWORK_NAME = "OSHA"
    FRAMEWORK_FULL_NAME = "Occupational Safety and Health Administration Standards"
    
    @property
    def sections(self) -> Dict[str, str]:
        return {
            "1904": "Recording and Reporting Occupational Injuries and Illnesses",
            "1910.132": "Personal Protective Equipment",
            "1910.134": "Respiratory Protection",
            "1910.146": "Permit-Required Confined Spaces",
            "1910.147": "Control of Hazardous Energy (Lockout/Tagout)",
            "1910.178": "Powered Industrial Trucks",
            "1910.212": "Machine Guarding",
            "1910.1200": "Hazard Communication",
            "1926": "Construction Standards",
            "1910.38": "Emergency Action Plans",
        }
    
    @property
    def check_prompts(self) -> Dict[str, str]:
        return {
            "ppe": "Check for PPE requirements and usage",
            "training": "Verify safety training documentation",
            "hazards": "Identify hazard reporting compliance",
            "incidents": "Check incident reporting requirements",
        }
    
    # Safety hazard keywords
    HAZARD_KEYWORDS = [
        "hazard", "danger", "injury", "accident", "incident",
        "exposure", "chemical", "electrical", "fall", "struck by",
        "caught in", "fire", "explosion", "toxic", "radiation"
    ]
    
    # PPE types
    PPE_TYPES = [
        "hard hat", "helmet", "safety glasses", "goggles", "face shield",
        "gloves", "safety shoes", "steel toe", "respirator", "mask",
        "ear plugs", "ear muffs", "high visibility", "vest", "harness"
    ]
    
    # Required documentation keywords
    REQUIRED_DOCS = {
        "sds": ["sds", "safety data sheet", "msds", "material safety"],
        "training_records": ["training record", "training log", "certification"],
        "incident_reports": ["incident report", "accident report", "injury log"],
        "inspection": ["inspection", "audit", "walkthrough", "assessment"]
    }
    
    def _rule_based_checks(self, content: str, documents: list):
        """Perform OSHA-specific rule-based checks."""
        content_lower = content.lower()
        
        # Check for workplace context
        workplace_terms = ["workplace", "employee", "worker", "job site", "facility", "factory", "warehouse"]
        has_workplace_context = any(term in content_lower for term in workplace_terms)
        
        if has_workplace_context or any(h in content_lower for h in self.HAZARD_KEYWORDS):
            # Check for hazard identification
            self._check_hazard_identification(content_lower)
            
            # Check for PPE requirements
            self._check_ppe_compliance(content_lower)
            
            # Check for training documentation
            self._check_training_requirements(content_lower)
            
            # Check for incident reporting
            self._check_incident_reporting(content_lower)
            
            # Check for emergency procedures
            self._check_emergency_procedures(content_lower)
            
            # Check for chemical/hazcom compliance
            self._check_hazcom_compliance(content_lower)
    
    def _check_hazard_identification(self, content: str):
        """Check for proper hazard identification and assessment."""
        hazards_mentioned = [h for h in self.HAZARD_KEYWORDS if h in content]
        
        if hazards_mentioned:
            # Check for risk assessment language
            risk_terms = ["risk assessment", "hazard analysis", "job safety analysis", "jsa", "risk control"]
            has_assessment = any(term in content for term in risk_terms)
            
            if not has_assessment:
                self._add_violation(
                    section="1910.132(d)",
                    severity=Severity.MEDIUM,
                    title="Missing Hazard Assessment",
                    description=f"Document mentions hazards ({', '.join(hazards_mentioned[:3])}) but no documented risk assessment found.",
                    evidence=f"Hazards mentioned: {', '.join(hazards_mentioned)}",
                    remedy="Conduct and document workplace hazard assessments. Implement Job Safety Analysis (JSA) for identified hazards."
                )
            
            # Check for control measures
            control_terms = ["control measure", "mitigation", "safeguard", "protective measure", "engineering control"]
            has_controls = any(term in content for term in control_terms)
            
            if not has_controls:
                self._add_violation(
                    section="1910.132(d)(2)",
                    severity=Severity.HIGH,
                    title="Missing Control Measures",
                    description="Hazards identified without documented control measures.",
                    evidence=f"Hazards found: {', '.join(hazards_mentioned[:3])}",
                    remedy="Document control measures for each identified hazard following the hierarchy of controls."
                )
    
    def _check_ppe_compliance(self, content: str):
        """Check for PPE requirements and compliance."""
        # Check if PPE is mentioned in hazardous context
        has_hazard = any(h in content for h in self.HAZARD_KEYWORDS)
        ppe_mentioned = [ppe for ppe in self.PPE_TYPES if ppe in content]
        
        if has_hazard:
            if not ppe_mentioned:
                self._add_violation(
                    section="1910.132",
                    severity=Severity.HIGH,
                    title="Missing PPE Requirements",
                    description="Document discusses hazards but does not specify required Personal Protective Equipment.",
                    evidence="Hazard context present without PPE specification",
                    remedy="Conduct PPE hazard assessment and specify required protective equipment for each task/hazard."
                )
            else:
                # Check for PPE training mention
                if "training" not in content or "ppe" not in content:
                    self._add_violation(
                        section="1910.132(f)",
                        severity=Severity.MEDIUM,
                        title="Missing PPE Training Documentation",
                        description=f"PPE mentioned ({', '.join(ppe_mentioned[:3])}) without training requirements.",
                        evidence=f"PPE types: {', '.join(ppe_mentioned)}",
                        remedy="Document PPE training for all employees. Training must cover when PPE is necessary, proper use, and maintenance."
                    )
    
    def _check_training_requirements(self, content: str):
        """Check for training documentation compliance."""
        training_required_for = {
            "chemical": "Hazard Communication (1910.1200)",
            "respirator": "Respiratory Protection (1910.134)",
            "confined space": "Confined Space Entry (1910.146)",
            "lockout": "Lockout/Tagout (1910.147)",
            "forklift": "Powered Industrial Trucks (1910.178)",
            "fall protection": "Fall Protection (1926.503)",
        }
        
        for keyword, standard in training_required_for.items():
            if keyword in content:
                if "training" not in content and "certified" not in content:
                    self._add_violation(
                        section=standard.split('(')[1].rstrip(')'),
                        severity=Severity.HIGH,
                        title=f"Missing {standard.split('(')[0].strip()} Training",
                        description=f"Document references '{keyword}' activities without training documentation.",
                        evidence=f"Found reference to: {keyword}",
                        remedy=f"Ensure all employees have documented training per {standard}."
                    )
    
    def _check_incident_reporting(self, content: str):
        """Check for incident reporting compliance."""
        incident_terms = ["injury", "accident", "incident", "fatality", "hospitalization"]
        has_incident = any(term in content for term in incident_terms)
        
        if has_incident:
            # Check for OSHA 300 log reference
            if "osha 300" not in content and "300 log" not in content and "injury log" not in content:
                self._add_violation(
                    section="1904.4",
                    severity=Severity.MEDIUM,
                    title="Missing OSHA 300 Log Reference",
                    description="Document discusses workplace injuries/incidents without OSHA 300 Log documentation.",
                    evidence="Incident mentioned without recordkeeping reference",
                    remedy="Maintain OSHA Form 300 (Log of Work-Related Injuries and Illnesses) and Form 301 (Injury and Illness Incident Report)."
                )
            
            # Check for timely reporting language
            if "fatality" in content or "hospitalization" in content:
                if "8 hour" not in content and "24 hour" not in content and "reported" not in content:
                    self._add_violation(
                        section="1904.39",
                        severity=Severity.CRITICAL,
                        title="Missing Fatality/Hospitalization Reporting",
                        description="Fatality or hospitalization mentioned without evidence of OSHA notification.",
                        evidence="Serious incident without reporting documentation",
                        remedy="Report fatalities within 8 hours, hospitalizations/amputations/eye loss within 24 hours to OSHA."
                    )
    
    def _check_emergency_procedures(self, content: str):
        """Check for emergency action plan compliance."""
        emergency_terms = ["fire", "evacuation", "emergency", "alarm", "exit"]
        has_emergency_context = any(term in content for term in emergency_terms)
        
        if has_emergency_context:
            required_elements = {
                "evacuation": ["evacuation route", "exit route", "escape route"],
                "alarm": ["alarm", "notification", "alert system"],
                "assembly": ["assembly point", "muster point", "meeting point"],
                "contacts": ["emergency contact", "911", "emergency number"]
            }
            
            missing = []
            for element, keywords in required_elements.items():
                if not any(kw in content for kw in keywords):
                    missing.append(element)
            
            if missing:
                self._add_violation(
                    section="1910.38",
                    severity=Severity.MEDIUM,
                    title="Incomplete Emergency Action Plan",
                    description=f"Emergency procedures may be missing elements: {', '.join(missing)}",
                    evidence=f"Missing: {', '.join(missing)}",
                    remedy="Review and update Emergency Action Plan to include all required elements per 1910.38."
                )
    
    def _check_hazcom_compliance(self, content: str):
        """Check for Hazard Communication compliance."""
        chemical_terms = ["chemical", "hazardous material", "toxic", "corrosive", "flammable"]
        has_chemicals = any(term in content for term in chemical_terms)
        
        if has_chemicals:
            # Check for SDS reference
            if not any(term in content for term in self.REQUIRED_DOCS["sds"]):
                self._add_violation(
                    section="1910.1200",
                    severity=Severity.HIGH,
                    title="Missing Safety Data Sheet Reference",
                    description="Document references hazardous chemicals without SDS documentation.",
                    evidence="Chemical hazards present without SDS reference",
                    remedy="Maintain Safety Data Sheets for all hazardous chemicals. Ensure employee access to SDSs."
                )
            
            # Check for labeling
            if "label" not in content and "labeled" not in content:
                self._add_violation(
                    section="1910.1200(f)",
                    severity=Severity.MEDIUM,
                    title="Missing Chemical Labeling",
                    description="Chemical hazards discussed without container labeling requirements.",
                    evidence="No labeling requirements documented",
                    remedy="Ensure all hazardous chemical containers are properly labeled with GHS-compliant labels."
                )
