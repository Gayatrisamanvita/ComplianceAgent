"""
ISO Compliance Agent - ISO 27001/27002 Information Security
"""
import re
from typing import Any, Dict, List
from .base_compliance import BaseComplianceAgent, Severity


class ISOAgent(BaseComplianceAgent):
    """Agent for ISO 27001 compliance checking."""
    
    FRAMEWORK_NAME = "ISO"
    FRAMEWORK_FULL_NAME = "ISO 27001 Information Security Management System"
    
    @property
    def sections(self) -> Dict[str, str]:
        return {
            "A.5": "Information Security Policies",
            "A.6": "Organization of Information Security",
            "A.7": "Human Resource Security",
            "A.8": "Asset Management",
            "A.9": "Access Control",
            "A.10": "Cryptography",
            "A.12": "Operations Security",
            "A.13": "Communications Security",
            "A.16": "Incident Management",
            "A.18": "Compliance",
        }
    
    @property
    def check_prompts(self) -> Dict[str, str]:
        return {
            "policy": "Check for security policy documentation",
            "access": "Verify access control implementation",
        }
    
    def _rule_based_checks(self, content: str, documents: list):
        content_lower = content.lower()
        
        security_terms = ["security", "information", "asset", "risk", "control"]
        if any(term in content_lower for term in security_terms):
            self._check_policy_documentation(content_lower)
            self._check_access_control(content_lower)
            self._check_asset_management(content_lower)
            self._check_incident_management(content_lower)
    
    def _check_policy_documentation(self, content: str):
        if "security" in content and "policy" not in content:
            self._add_violation(
                section="A.5.1",
                severity=Severity.MEDIUM,
                title="Missing Security Policy Reference",
                description="Security context without policy documentation.",
                evidence="No policy reference found",
                remedy="Document and maintain information security policies."
            )
    
    def _check_access_control(self, content: str):
        if "access" in content:
            if "review" not in content and "audit" not in content:
                self._add_violation(
                    section="A.9.2",
                    severity=Severity.MEDIUM,
                    title="Missing Access Review",
                    description="Access mentioned without review procedures.",
                    evidence="Access context without review",
                    remedy="Implement regular access rights reviews."
                )
    
    def _check_asset_management(self, content: str):
        if "asset" in content and "inventory" not in content:
            self._add_violation(
                section="A.8.1",
                severity=Severity.LOW,
                title="Missing Asset Inventory",
                description="Assets mentioned without inventory reference.",
                evidence="No asset inventory",
                remedy="Maintain an inventory of information assets."
            )
    
    def _check_incident_management(self, content: str):
        incident_terms = ["incident", "breach", "security event"]
        if any(term in content for term in incident_terms):
            if "procedure" not in content and "response" not in content:
                self._add_violation(
                    section="A.16.1",
                    severity=Severity.HIGH,
                    title="Missing Incident Response Procedure",
                    description="Security incidents without response procedures.",
                    evidence="Incident without procedure",
                    remedy="Establish incident response procedures."
                )
