"""
GDPR Compliance Agent - General Data Protection Regulation
"""
import re
from typing import Any, Dict, List

from .base_compliance import BaseComplianceAgent, Severity


class GDPRAgent(BaseComplianceAgent):
    """Agent for GDPR compliance checking."""
    
    FRAMEWORK_NAME = "GDPR"
    FRAMEWORK_FULL_NAME = "General Data Protection Regulation"
    
    @property
    def sections(self) -> Dict[str, str]:
        return {
            "Article 5": "Principles relating to processing of personal data",
            "Article 6": "Lawfulness of processing",
            "Article 7": "Conditions for consent",
            "Article 9": "Processing of special categories of data",
            "Article 12": "Transparent information and communication",
            "Article 13": "Information to be provided (data collection)",
            "Article 15": "Right of access",
            "Article 17": "Right to erasure",
            "Article 25": "Data protection by design and default",
            "Article 32": "Security of processing",
            "Article 33": "Notification of personal data breach",
            "Article 35": "Data protection impact assessment",
            "Article 44": "General principle for international transfers",
        }
    
    @property
    def check_prompts(self) -> Dict[str, str]:
        return {
            "consent": "Check for valid consent mechanisms",
            "data_minimization": "Verify data minimization principles",
            "purpose_limitation": "Check purpose limitation compliance",
            "rights": "Verify data subject rights implementation",
        }
    
    # Personal data patterns
    PERSONAL_DATA_PATTERNS = {
        "email": (r'[\w\.-]+@[\w\.-]+\.\w+', "Email Address"),
        "eu_phone": (r'\+?[0-9]{1,3}[\s-]?[0-9]{2,4}[\s-]?[0-9]{4,10}', "Phone Number"),
        "ip_address": (r'\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b', "IP Address"),
        "national_id": (r'\b[A-Z]{2}\d{6,12}\b', "National ID"),
        "iban": (r'\b[A-Z]{2}\d{2}[A-Z0-9]{4}\d{7}([A-Z0-9]?){0,16}\b', "IBAN"),
        "passport": (r'\b[A-Z]{1,2}\d{6,9}\b', "Passport Number"),
    }
    
    # Special category data keywords (Article 9)
    SPECIAL_CATEGORY_KEYWORDS = [
        "racial origin", "ethnic origin", "political opinion", "religious belief",
        "philosophical belief", "trade union", "genetic data", "biometric",
        "health data", "sex life", "sexual orientation"
    ]
    
    # EU country references
    EU_COUNTRIES = [
        "austria", "belgium", "bulgaria", "croatia", "cyprus", "czech",
        "denmark", "estonia", "finland", "france", "germany", "greece",
        "hungary", "ireland", "italy", "latvia", "lithuania", "luxembourg",
        "malta", "netherlands", "poland", "portugal", "romania", "slovakia",
        "slovenia", "spain", "sweden", "european union", "eu citizen"
    ]
    
    def _rule_based_checks(self, content: str, documents: list):
        """Perform GDPR-specific rule-based checks."""
        content_lower = content.lower()
        
        # Check for EU context
        has_eu_context = any(country in content_lower for country in self.EU_COUNTRIES)
        
        if has_eu_context or self._has_personal_data(content):
            # Check for personal data exposure
            self._check_personal_data(content)
            
            # Check for consent requirements
            self._check_consent(content_lower)
            
            # Check for special category data
            self._check_special_category_data(content_lower)
            
            # Check for data transfer issues
            self._check_data_transfers(content_lower)
            
            # Check for data retention
            self._check_data_retention(content_lower)
            
            # Check for privacy notice requirements
            self._check_privacy_notice(content_lower)
    
    def _has_personal_data(self, content: str) -> bool:
        """Check if content contains personal data."""
        for pattern, _ in self.PERSONAL_DATA_PATTERNS.values():
            if re.search(pattern, content, re.IGNORECASE):
                return True
        return False
    
    def _check_personal_data(self, content: str):
        """Check for exposed personal data."""
        findings = []
        for pattern_name, (pattern, description) in self.PERSONAL_DATA_PATTERNS.items():
            matches = re.findall(pattern, content, re.IGNORECASE)
            if matches:
                findings.append((description, len(matches)))
        
        if findings:
            details = ", ".join([f"{desc}: {count}" for desc, count in findings])
            self._add_violation(
                section="Article 5(1)(f)",
                severity=Severity.MEDIUM,
                title="Personal Data Exposure",
                description=f"Document contains personal data that may require protection measures. Found: {details}",
                evidence=f"Personal data types found: {details}",
                remedy="Ensure appropriate security measures, lawful basis for processing, and data subject notification."
            )
    
    def _check_consent(self, content: str):
        """Check for consent mechanism compliance."""
        has_personal_data = self._has_personal_data(content.upper())
        
        consent_terms = ["consent", "agree", "opt-in", "permission", "authorize"]
        has_consent_language = any(term in content for term in consent_terms)
        
        # Check for problematic consent patterns
        problematic_patterns = [
            ("pre-ticked", "Pre-ticked consent boxes"),
            ("implied consent", "Implied consent language"),
            ("by continuing", "Consent by action/browsing"),
            ("bundled consent", "Bundled consent practices"),
        ]
        
        for pattern, description in problematic_patterns:
            if pattern in content:
                self._add_violation(
                    section="Article 7",
                    severity=Severity.HIGH,
                    title=f"Invalid Consent: {description}",
                    description=f"Document indicates use of '{description}' which does not meet GDPR consent requirements.",
                    evidence=f"Found reference to: {pattern}",
                    remedy="Implement clear, affirmative consent mechanisms. Consent must be freely given, specific, informed, and unambiguous."
                )
        
        # Check for missing consent when processing personal data
        if has_personal_data and not has_consent_language:
            # Check for other lawful bases
            lawful_bases = ["legitimate interest", "contract", "legal obligation", "vital interest", "public interest"]
            has_lawful_basis = any(basis in content for basis in lawful_bases)
            
            if not has_lawful_basis:
                self._add_violation(
                    section="Article 6",
                    severity=Severity.HIGH,
                    title="Missing Lawful Basis",
                    description="Document processes personal data without clear indication of lawful basis (consent or other Article 6 basis).",
                    evidence="No consent language or lawful basis documentation found",
                    remedy="Document the lawful basis for processing. Obtain explicit consent or establish another valid legal basis."
                )
    
    def _check_special_category_data(self, content: str):
        """Check for special category data handling."""
        for keyword in self.SPECIAL_CATEGORY_KEYWORDS:
            if keyword in content:
                # Check for explicit consent
                if "explicit consent" not in content:
                    self._add_violation(
                        section="Article 9",
                        severity=Severity.CRITICAL,
                        title="Special Category Data Processing",
                        description=f"Document contains special category data ({keyword}) which requires explicit consent or specific legal basis.",
                        evidence=f"Found special category reference: {keyword}",
                        remedy="Obtain explicit consent for special category data. Document the specific Article 9(2) exception that applies."
                    )
                break
    
    def _check_data_transfers(self, content: str):
        """Check for international data transfer issues."""
        non_eu_countries = [
            "united states", "usa", "china", "india", "russia", "brazil",
            "third country", "international transfer", "cross-border"
        ]
        
        transfer_indicators = any(country in content for country in non_eu_countries)
        
        if transfer_indicators:
            # Check for transfer mechanisms
            valid_mechanisms = [
                "standard contractual clauses", "scc", "adequacy decision",
                "binding corporate rules", "bcr", "privacy shield"  # Note: Privacy Shield invalidated
            ]
            has_mechanism = any(mech in content for mech in valid_mechanisms)
            
            if not has_mechanism:
                self._add_violation(
                    section="Article 44-49",
                    severity=Severity.HIGH,
                    title="International Data Transfer Concern",
                    description="Document indicates international data transfer without clear legal transfer mechanism.",
                    evidence="Reference to non-EU country found without transfer mechanism",
                    remedy="Implement Standard Contractual Clauses (SCCs), obtain adequacy decision, or establish other valid transfer mechanism."
                )
    
    def _check_data_retention(self, content: str):
        """Check for data retention policy compliance."""
        retention_terms = ["retention", "retain", "store", "keep", "archive"]
        has_retention_context = any(term in content for term in retention_terms)
        
        if has_retention_context:
            # Check for indefinite retention
            if "indefinite" in content or "forever" in content or "permanent" in content:
                self._add_violation(
                    section="Article 5(1)(e)",
                    severity=Severity.MEDIUM,
                    title="Storage Limitation Concern",
                    description="Document indicates indefinite data retention, which may violate storage limitation principle.",
                    evidence="Found reference to indefinite/permanent data retention",
                    remedy="Establish clear retention periods. Data should be kept only as long as necessary for the processing purpose."
                )
    
    def _check_privacy_notice(self, content: str):
        """Check for privacy notice requirements."""
        # If this appears to be a privacy notice, check for required elements
        if "privacy" in content and ("notice" in content or "policy" in content):
            required_elements = {
                "identity": ["controller", "company name", "organization"],
                "contact": ["contact", "email", "address", "dpo"],
                "purposes": ["purpose", "why we collect", "use your data"],
                "rights": ["rights", "access", "erasure", "rectification"],
                "retention": ["retention", "how long", "keep your data"],
            }
            
            missing_elements = []
            for element, keywords in required_elements.items():
                if not any(kw in content for kw in keywords):
                    missing_elements.append(element)
            
            if missing_elements:
                self._add_violation(
                    section="Article 13-14",
                    severity=Severity.MEDIUM,
                    title="Incomplete Privacy Notice",
                    description=f"Privacy notice may be missing required elements: {', '.join(missing_elements)}",
                    evidence=f"Missing: {', '.join(missing_elements)}",
                    remedy="Update privacy notice to include all Article 13/14 required information."
                )
