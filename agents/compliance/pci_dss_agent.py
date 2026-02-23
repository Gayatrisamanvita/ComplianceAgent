"""
PCI-DSS Compliance Agent - Payment Card Industry Data Security Standard
"""
import re
from typing import Any, Dict, List
from .base_compliance import BaseComplianceAgent, Severity


class PCIDSSAgent(BaseComplianceAgent):
    """Agent for PCI-DSS compliance checking."""
    
    FRAMEWORK_NAME = "PCI-DSS"
    FRAMEWORK_FULL_NAME = "Payment Card Industry Data Security Standard"
    
    @property
    def sections(self) -> Dict[str, str]:
        return {
            "Req 3": "Protect stored account data",
            "Req 4": "Protect cardholder data with strong cryptography",
            "Req 7": "Restrict access to cardholder data by business need",
            "Req 8": "Identify users and authenticate access",
            "Req 10": "Log and monitor all access to system components",
        }
    
    @property
    def check_prompts(self) -> Dict[str, str]:
        return {"card_data": "Check for unprotected cardholder data"}
    
    CARD_PATTERNS = {
        "pan": (r'\b(?:4[0-9]{12}(?:[0-9]{3})?|5[1-5][0-9]{14})\b', "PAN"),
        "cvv": (r'\b(?:CVV|CVC)[:\s]*\d{3,4}\b', "CVV"),
    }
    
    def _rule_based_checks(self, content: str, documents: list):
        content_lower = content.lower()
        payment_terms = ["payment", "credit card", "cardholder", "transaction"]
        
        if any(term in content_lower for term in payment_terms):
            self._check_card_data(content)
            self._check_encryption(content_lower)
    
    def _check_card_data(self, content: str):
        for name, (pattern, desc) in self.CARD_PATTERNS.items():
            if re.search(pattern, content, re.IGNORECASE):
                self._add_violation(
                    section="Req 3.4",
                    severity=Severity.CRITICAL,
                    title=f"Exposed {desc}",
                    description=f"Card data ({desc}) found in document.",
                    evidence=f"Pattern: {name}",
                    remedy="Encrypt or tokenize card data."
                )
    
    def _check_encryption(self, content: str):
        if "card" in content and "encrypt" not in content:
            self._add_violation(
                section="Req 3.4",
                severity=Severity.HIGH,
                title="Missing Encryption",
                description="Card data context without encryption.",
                evidence="No encryption reference",
                remedy="Use AES-256 encryption for stored card data."
            )
