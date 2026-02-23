"""
HIPAA Compliance Agent - Health Insurance Portability and Accountability Act
"""
import re
from typing import Any, Dict, List

from .base_compliance import BaseComplianceAgent, Severity


class HIPAAAgent(BaseComplianceAgent):
    """Agent for HIPAA compliance checking."""
    
    FRAMEWORK_NAME = "HIPAA"
    FRAMEWORK_FULL_NAME = "Health Insurance Portability and Accountability Act"
    
    @property
    def sections(self) -> Dict[str, str]:
        return {
            "164.502": "Uses and Disclosures of PHI",
            "164.514": "De-identification of PHI",
            "164.524": "Access of Individuals to PHI",
            "164.528": "Accounting of Disclosures",
            "164.530": "Administrative Requirements",
            "164.308": "Administrative Safeguards",
            "164.310": "Physical Safeguards",
            "164.312": "Technical Safeguards",
            "164.316": "Policies and Procedures",
            "164.402": "Breach Notification",
        }
    
    @property
    def check_prompts(self) -> Dict[str, str]:
        return {
            "phi_exposure": "Check for unprotected PHI (Protected Health Information)",
            "access_control": "Verify access control policies are in place",
            "encryption": "Check for encryption requirements",
            "audit_controls": "Verify audit controls and logging",
        }
    
    # PHI identifiers to check for
    PHI_PATTERNS = {
        "ssn": (r'\b\d{3}-\d{2}-\d{4}\b', "Social Security Number"),
        "mrn": (r'\b(?:MRN|Medical Record)[:\s#]*\d+\b', "Medical Record Number"),
        "dob": (r'\b(?:DOB|Date of Birth|Birth Date)[:\s]*\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b', "Date of Birth"),
        "phone": (r'\b\d{3}[-.]?\d{3}[-.]?\d{4}\b', "Phone Number"),
        "email": (r'[\w\.-]+@[\w\.-]+\.\w+', "Email Address"),
        "diagnosis": (r'\b(?:diagnosis|diagnosed with|condition)[:\s]+[A-Za-z\s]+\b', "Diagnosis Information"),
        "insurance_id": (r'\b(?:insurance|policy)[:\s#]*[A-Z0-9]+\b', "Insurance ID"),
    }
    
    # Keywords indicating sensitive health information
    HEALTH_KEYWORDS = [
        "patient", "diagnosis", "treatment", "prescription", "medication",
        "medical history", "health condition", "symptoms", "prognosis",
        "surgery", "hospital", "physician", "doctor", "nurse", "lab results",
        "blood test", "radiology", "mental health", "psychiatric", "hiv", "aids",
        "cancer", "diabetes", "pregnancy", "genetic", "substance abuse"
    ]
    
    def _rule_based_checks(self, content: str, documents: list):
        """Perform HIPAA-specific rule-based checks."""
        content_lower = content.lower()
        
        # Check for PHI patterns
        self._check_phi_patterns(content, documents)
        
        # Check for unencrypted transmission indicators
        self._check_transmission_security(content_lower)
        
        # Check for missing consent/authorization
        self._check_authorization(content_lower)
        
        # Check for proper de-identification
        self._check_deidentification(content, documents)
        
        # Check for minimum necessary standard
        self._check_minimum_necessary(content, documents)
    
    def _check_phi_patterns(self, content: str, documents: list):
        """Check for exposed PHI patterns."""
        for pattern_name, (pattern, description) in self.PHI_PATTERNS.items():
            matches = re.findall(pattern, content, re.IGNORECASE)
            if matches:
                # Check if this appears in a health context
                has_health_context = any(
                    keyword in content.lower() 
                    for keyword in self.HEALTH_KEYWORDS
                )
                
                if has_health_context:
                    self._add_violation(
                        section="164.502",
                        severity=Severity.HIGH if pattern_name == "ssn" else Severity.MEDIUM,
                        title=f"Exposed {description}",
                        description=f"Found {len(matches)} instance(s) of {description} in document with health-related content. This may constitute unprotected PHI disclosure.",
                        evidence=f"Pattern found: {matches[0] if matches else 'N/A'}",
                        remedy=f"Redact or encrypt {description}. Ensure proper authorization before disclosure. Consider de-identification per §164.514."
                    )
    
    def _check_transmission_security(self, content: str):
        """Check for insecure transmission indicators."""
        insecure_indicators = [
            ("unencrypted", "Unencrypted data transmission"),
            ("plain text password", "Plain text credentials"),
            ("fax.*phi", "PHI sent via unsecured fax"),
            ("email.*patient.*info", "Patient info via unencrypted email"),
        ]
        
        for pattern, description in insecure_indicators:
            if re.search(pattern, content, re.IGNORECASE):
                self._add_violation(
                    section="164.312(e)",
                    severity=Severity.HIGH,
                    title="Transmission Security Concern",
                    description=f"Document indicates potential {description.lower()}, which may violate HIPAA transmission security requirements.",
                    evidence=f"Found reference to: {pattern}",
                    remedy="Implement encryption for all electronic PHI transmissions. Use secure communication channels."
                )
    
    def _check_authorization(self, content: str):
        """Check for missing authorization language."""
        # Check if document contains PHI but no authorization mention
        has_phi_context = any(keyword in content for keyword in self.HEALTH_KEYWORDS)
        has_authorization = any(
            term in content for term in [
                "authorization", "consent", "hipaa authorization",
                "patient consent", "disclosure authorization"
            ]
        )
        
        if has_phi_context and not has_authorization:
            # Check if this is a patient record or communication
            if any(term in content for term in ["patient record", "medical record", "health record"]):
                self._add_violation(
                    section="164.508",
                    severity=Severity.MEDIUM,
                    title="Missing Authorization Documentation",
                    description="Document contains health information but no visible authorization or consent documentation.",
                    evidence="No authorization language found in document containing PHI",
                    remedy="Ensure valid HIPAA authorization is obtained and documented before PHI disclosure."
                )
    
    def _check_deidentification(self, content: str, documents: list):
        """Check de-identification compliance."""
        # Check if document claims to be de-identified but contains identifiers
        if "de-identified" in content.lower() or "deidentified" in content.lower():
            # Check for remaining identifiers
            identifiers_found = []
            for pattern_name, (pattern, desc) in self.PHI_PATTERNS.items():
                if re.search(pattern, content, re.IGNORECASE):
                    identifiers_found.append(desc)
            
            if identifiers_found:
                self._add_violation(
                    section="164.514",
                    severity=Severity.CRITICAL,
                    title="Incomplete De-identification",
                    description=f"Document claims to be de-identified but contains the following identifiers: {', '.join(identifiers_found)}",
                    evidence=f"Found identifiers: {', '.join(identifiers_found)}",
                    remedy="Remove all 18 HIPAA identifiers or obtain expert determination for proper de-identification."
                )
    
    def _check_minimum_necessary(self, content: str, documents: list):
        """Check for minimum necessary standard compliance."""
        # Check for tables/records with excessive data
        for doc in documents:
            if hasattr(doc, 'tables') and doc.tables:
                for table in doc.tables:
                    if hasattr(table, 'columns'):
                        sensitive_cols = [
                            col for col in table.columns
                            if any(term in str(col).lower() for term in [
                                'ssn', 'social security', 'full address',
                                'credit card', 'bank account', 'income'
                            ])
                        ]
                        if sensitive_cols:
                            self._add_violation(
                                section="164.502(b)",
                                severity=Severity.MEDIUM,
                                title="Potential Minimum Necessary Violation",
                                description=f"Table contains columns that may exceed minimum necessary requirements: {', '.join(str(c) for c in sensitive_cols)}",
                                evidence=f"Sensitive columns found: {sensitive_cols}",
                                remedy="Review data sharing to ensure only minimum necessary information is disclosed for the intended purpose."
                            )
