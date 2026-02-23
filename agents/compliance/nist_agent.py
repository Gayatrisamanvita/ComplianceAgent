"""
NIST Compliance Agent - NIST Cybersecurity Framework
"""
import re
from typing import Any, Dict, List
from .base_compliance import BaseComplianceAgent, Severity


class NISTAgent(BaseComplianceAgent):
    """Agent for NIST CSF compliance checking."""
    
    FRAMEWORK_NAME = "NIST"
    FRAMEWORK_FULL_NAME = "NIST Cybersecurity Framework"
    
    @property
    def sections(self) -> Dict[str, str]:
        return {
            "ID": "Identify - Asset management, risk assessment",
            "PR": "Protect - Access control, awareness, data security",
            "DE": "Detect - Anomalies, continuous monitoring",
            "RS": "Respond - Response planning, communications",
            "RC": "Recover - Recovery planning, improvements",
        }
    
    @property
    def check_prompts(self) -> Dict[str, str]:
        return {"csf": "Check for NIST CSF function coverage"}
    
    def _rule_based_checks(self, content: str, documents: list):
        content_lower = content.lower()
        
        cyber_terms = ["cybersecurity", "security", "risk", "threat", "vulnerability"]
        if any(term in content_lower for term in cyber_terms):
            self._check_identify_function(content_lower)
            self._check_protect_function(content_lower)
            self._check_detect_function(content_lower)
            self._check_respond_function(content_lower)
            self._check_recover_function(content_lower)
    
    def _check_identify_function(self, content: str):
        if "asset" in content or "system" in content:
            if "inventory" not in content and "classification" not in content:
                self._add_violation(
                    section="ID.AM",
                    severity=Severity.MEDIUM,
                    title="Missing Asset Identification",
                    description="Assets mentioned without inventory/classification.",
                    evidence="No asset management",
                    remedy="Implement asset inventory and classification."
                )
        
        if "risk" in content and "assessment" not in content:
            self._add_violation(
                section="ID.RA",
                severity=Severity.MEDIUM,
                title="Missing Risk Assessment",
                description="Risk mentioned without assessment documentation.",
                evidence="No risk assessment",
                remedy="Conduct and document risk assessments."
            )
    
    def _check_protect_function(self, content: str):
        if "access" in content and "control" not in content:
            self._add_violation(
                section="PR.AC",
                severity=Severity.MEDIUM,
                title="Missing Access Controls",
                description="Access without control measures.",
                evidence="No access control",
                remedy="Implement access control policies."
            )
    
    def _check_detect_function(self, content: str):
        if "monitor" in content or "detect" in content:
            if "continuous" not in content and "real-time" not in content:
                self._add_violation(
                    section="DE.CM",
                    severity=Severity.LOW,
                    title="Non-Continuous Monitoring",
                    description="Monitoring without continuous coverage.",
                    evidence="No continuous monitoring",
                    remedy="Implement continuous security monitoring."
                )
    
    def _check_respond_function(self, content: str):
        incident_terms = ["incident", "breach", "attack"]
        if any(term in content for term in incident_terms):
            if "response plan" not in content and "incident response" not in content:
                self._add_violation(
                    section="RS.RP",
                    severity=Severity.HIGH,
                    title="Missing Incident Response Plan",
                    description="Incidents discussed without response plan.",
                    evidence="No response plan",
                    remedy="Develop and maintain incident response plan."
                )
    
    def _check_recover_function(self, content: str):
        if "recovery" in content or "restore" in content:
            if "plan" not in content and "procedure" not in content:
                self._add_violation(
                    section="RC.RP",
                    severity=Severity.MEDIUM,
                    title="Missing Recovery Plan",
                    description="Recovery mentioned without documented plan.",
                    evidence="No recovery plan",
                    remedy="Document recovery plans and procedures."
                )
