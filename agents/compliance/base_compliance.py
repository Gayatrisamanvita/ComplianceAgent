"""
Base Compliance Agent - Abstract base for all compliance-specific agents.
"""
from abc import abstractmethod
from typing import Any, Dict, List, Optional
from dataclasses import dataclass, field
from enum import Enum
import json
import re
import logging

import sys
sys.path.append('../..')
from agents.base_agent import BaseAgent

# Import RAG components
try:
    from rag.knowledge_base import KnowledgeBase
    from rag.compliance_registry import ComplianceRegistry
    from rag.web_search import WebSearcher
    HAS_RAG = True
except ImportError:
    HAS_RAG = False

# Import VLM analyzer
try:
    from agents.vlm_analyzer import VLMAnalyzer, ImageAnalysisResult
    HAS_VLM = True
except ImportError:
    HAS_VLM = False
    VLMAnalyzer = None
    ImageAnalysisResult = None

logger = logging.getLogger(__name__)


class Severity(Enum):
    """Violation severity levels."""
    CRITICAL = "CRITICAL"
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"


@dataclass
class Violation:
    """Represents a compliance violation."""
    violation_id: str
    framework: str
    severity: Severity
    section: str
    title: str
    description: str
    evidence: str
    location: str  # Where in the document
    remedy: str
    page_num: Optional[int] = None
    bbox: Optional[tuple] = None  # For PDF annotation


@dataclass 
class ComplianceReport:
    """Represents a compliance audit report for a specific framework."""
    framework: str
    overall_score: float  # 0-10
    status: str  # PASS, FAIL, WARNING
    total_violations: int
    critical_count: int
    high_count: int
    medium_count: int
    low_count: int
    violations: List[Violation] = field(default_factory=list)
    summary: str = ""
    detailed_findings: Dict[str, Any] = field(default_factory=dict)
    recommendations: List[str] = field(default_factory=list)


class BaseComplianceAgent(BaseAgent):
    """Base class for all compliance-specific agents."""
    
    FRAMEWORK_NAME = "BASE"
    FRAMEWORK_FULL_NAME = "Base Compliance Framework"
    
    # Shared KB and registry instances
    _knowledge_base: Optional['KnowledgeBase'] = None
    _registry: Optional['ComplianceRegistry'] = None
    _web_searcher: Optional['WebSearcher'] = None
    _vlm_analyzer: Optional['VLMAnalyzer'] = None  # Shared VLM instance
    
    def __init__(self, rag_retriever=None, **kwargs):
        super().__init__(**kwargs)
        self.rag_retriever = rag_retriever
        self.violations: List[Violation] = []
        self._kb_context: str = ""  # Cached KB context for this framework
        
        # Initialize shared RAG components once
        self._init_rag_components()
    
    def _init_rag_components(self):
        """Initialize shared RAG components (only once per class)."""
        if not HAS_RAG:
            logger.debug("RAG components not available")
            return
        
        if BaseComplianceAgent._knowledge_base is None:
            try:
                BaseComplianceAgent._knowledge_base = KnowledgeBase()
                BaseComplianceAgent._registry = ComplianceRegistry()
                BaseComplianceAgent._web_searcher = WebSearcher()
                logger.info("RAG components initialized")
            except Exception as e:
                logger.warning(f"Failed to initialize RAG: {e}")
    
    def _ensure_knowledge_base(self) -> bool:
        """
        Ensure knowledge base exists for this framework.
        If not, auto-learn from web search and scraping.
        
        Returns:
            True if KB is available, False otherwise
        """
        if not HAS_RAG or not self._knowledge_base:
            return False
        
        framework = self.FRAMEWORK_NAME
        
        # Check if KB already exists
        if self._knowledge_base.has_knowledge_base(framework):
            logger.debug(f"KB exists for {framework}")
            return True
        
        # Check if previously learned (in registry but KB deleted)
        if self._registry and self._registry.is_learned(framework):
            logger.info(f"{framework} in registry but KB missing, attempting rebuild")
        
        # Auto-learn: fetch rules from web
        logger.info(f"Auto-learning knowledge base for {framework}...")
        
        if not self._web_searcher:
            return False
        
        try:
            # Fetch framework rules from web
            result = self._web_searcher.fetch_framework_rules(
                framework, 
                llm=self.llm_provider if hasattr(self, 'llm_provider') else None
            )
            
            if result.get("success") and result.get("rules_content"):
                # Create KB from scraped content
                success = self._knowledge_base.create_framework_from_content(
                    framework=framework,
                    content=result["rules_content"],
                    source_url=result.get("source_url")
                )
                
                if success:
                    # Register in compliance registry
                    if self._registry:
                        self._registry.register_compliance(
                            framework=framework,
                            source_url=result.get("source_url"),
                            keywords=result.get("keywords", []),
                            description=f"Auto-learned {self.FRAMEWORK_FULL_NAME} regulations"
                        )
                    logger.info(f"Successfully auto-learned KB for {framework}")
                    return True
            else:
                # Fallback: use web search summaries
                summary = self._web_searcher.search_and_summarize_rules(
                    framework,
                    llm=self.llm_provider if hasattr(self, 'llm_provider') else None
                )
                if summary:
                    self._knowledge_base.create_framework_from_content(
                        framework=framework,
                        content=summary,
                        source_url="web_search_summary"
                    )
                    logger.info(f"Created KB for {framework} from web search summary")
                    return True
                    
        except Exception as e:
            logger.warning(f"Auto-learn failed for {framework}: {e}")
        
        return False
    
    def _get_kb_context(self, query: str = None) -> str:
        """
        Get knowledge base context for the current framework.
        
        Args:
            query: Optional specific query, defaults to general compliance context
            
        Returns:
            Relevant KB context as string
        """
        if self._kb_context:
            return self._kb_context
        
        if not HAS_RAG or not self._knowledge_base:
            return ""
        
        # Ensure KB exists (auto-learn if needed)
        if not self._ensure_knowledge_base():
            return ""
        
        try:
            # Get comprehensive context
            context = self._knowledge_base.get_framework_context(
                self.FRAMEWORK_NAME,
                queries=[
                    query or "key compliance requirements",
                    "common violations and penalties",
                    "documentation requirements"
                ],
                max_results=10
            )
            self._kb_context = context
            return context
        except Exception as e:
            logger.warning(f"Failed to get KB context: {e}")
            return ""
    
    @property
    @abstractmethod
    def sections(self) -> Dict[str, str]:
        """Return framework-specific sections/regulations."""
        pass
    
    @property
    @abstractmethod
    def check_prompts(self) -> Dict[str, str]:
        """Return prompts for specific compliance checks."""
        pass

    
    def process(self, data: Any) -> Dict[str, Any]:
        """
        Process content and check for compliance violations.
        
        Args:
            data: Dictionary containing parsed document data
            
        Returns:
            ComplianceReport as dictionary
        """
        self.violations = []
        
        if isinstance(data, dict):
            content = data.get("combined_content", "")
            documents = data.get("documents", [])
        else:
            content = str(data)
            documents = []
        
        # Perform compliance checks
        self._perform_checks(content, documents)
        
        # Generate report
        report = self._generate_report(content)
        
        return self._report_to_dict(report)
    
    def _perform_checks(self, content: str, documents: list):
        """Perform all compliance checks. Override in subclasses."""
        # Run LLM-based analysis
        if self.llm:
            self._llm_analysis(content)
        
        # Run rule-based checks
        self._rule_based_checks(content, documents)
        
        # Run VLM image analysis (only if images exist)
        self._analyze_images(documents)
    
    def _analyze_images(self, documents: list):
        """Analyze images in documents for compliance violations using VLM."""
        if not HAS_VLM:
            return
        
        # Collect all images from documents
        images = []
        for doc in documents:
            if hasattr(doc, 'images') and doc.images:
                for img in doc.images:
                    if hasattr(img, 'bytes') and img.bytes:
                        images.append(img)
                    elif hasattr(img, 'data') and img.data:
                        images.append(img)
        
        # Skip if no images
        if not images:
            return
        
        logger.info(f"Analyzing {len(images)} images for {self.FRAMEWORK_NAME} compliance")
        
        # Initialize VLM analyzer (shared instance)
        if BaseComplianceAgent._vlm_analyzer is None:
            try:
                BaseComplianceAgent._vlm_analyzer = VLMAnalyzer()
            except Exception as e:
                logger.warning(f"Failed to initialize VLM: {e}")
                return
        
        if not BaseComplianceAgent._vlm_analyzer.is_available:
            logger.debug("VLM not available")
            return
        
        # Analyze each image
        for i, img in enumerate(images):
            try:
                image_bytes = getattr(img, 'bytes', None) or getattr(img, 'data', None)
                if not image_bytes:
                    continue
                
                result = BaseComplianceAgent._vlm_analyzer.analyze_compliance_image(
                    image_bytes,
                    self.FRAMEWORK_NAME
                )
                
                if result and result.detected_issues:
                    self._add_vlm_violation(result, i + 1)
                    
            except Exception as e:
                logger.warning(f"VLM analysis error for image {i+1}: {e}")
    
    def _add_vlm_violation(self, result: 'ImageAnalysisResult', image_num: int):
        """Convert VLM analysis result to compliance violation."""
        severity_map = {
            "CRITICAL": Severity.CRITICAL,
            "HIGH": Severity.HIGH,
            "MEDIUM": Severity.MEDIUM,
            "LOW": Severity.LOW,
            "NONE": Severity.LOW
        }
        
        for i, issue in enumerate(result.detected_issues[:3]):  # Limit per image
            self._add_violation(
                section=f"VLM-{self.FRAMEWORK_NAME}",
                severity=severity_map.get(result.severity, Severity.MEDIUM),
                title=f"Image {image_num}: Visual Compliance Issue",
                description=issue[:500],
                evidence=f"VLM analysis of image {image_num}: {result.description[:200]}",
                remedy=f"Review the identified issue in image {image_num} and address the {self.FRAMEWORK_NAME} compliance concern."
            )
    
    def _llm_analysis(self, content: str):
        """Use LLM to analyze content for violations with specific regulation citations."""
        
        # Get KB context for this framework (auto-learns if needed)
        kb_context = self._get_kb_context()
        
        kb_section = ""
        if kb_context:
            kb_section = f"""
===== REGULATORY REFERENCE MATERIAL =====
{kb_context[:5000]}
===== END REFERENCE MATERIAL =====

Use the above regulatory reference material to ensure accurate citation of specific regulation clauses.
"""
        
        system_prompt = f"""You are a certified {self.FRAMEWORK_FULL_NAME} compliance auditor conducting a formal regulatory audit.

PROFESSIONAL STANDARDS:
- Use formal, professional audit language throughout
- Cite SPECIFIC regulation clauses (e.g., "14 CFR 43.11(a)(2)" not just "14 CFR 43")
- Provide evidence-based findings with direct document references
- Ensure each violation addresses ONE clear, distinct issue
- Recommendations must be ACTIONABLE with specific steps and timeframes

For each violation identified, you MUST provide:
1. REGULATION: Exact regulation section/clause violated (e.g., "14 CFR 91.409(a)(1)")
2. SEVERITY: Based on safety/compliance impact:
   - CRITICAL: Immediate safety risk or major regulatory breach
   - HIGH: Significant compliance gap requiring prompt action
   - MEDIUM: Moderate issue requiring scheduled remediation
   - LOW: Minor documentation or procedural improvement needed
3. DESCRIPTION: Clear, specific description of the non-compliance
4. EVIDENCE: Direct quote or reference from the audited content
5. REMEDIATION: Specific, actionable steps with responsible party and timeline

Maintain objectivity and base all findings on documented evidence."""

        prompt = f"""COMPLIANCE AUDIT ANALYSIS
Framework: {self.FRAMEWORK_NAME}
{kb_section}
===== CONTENT UNDER AUDIT =====
{content[:10000]}
===== END CONTENT =====

Perform a thorough compliance analysis and return findings as a JSON array:

[
    {{
        "section": "[Specific regulation clause, e.g., 14 CFR 43.11(a)(2)]",
        "severity": "[CRITICAL|HIGH|MEDIUM|LOW]",
        "title": "[Concise violation title - single issue only]",
        "description": "[Detailed description of non-compliance with regulatory context]",
        "evidence": "[Direct quote or specific reference from audited content]",
        "remedy": "[Specific action required, responsible party, and deadline - e.g., 'Maintenance supervisor must update inspection logs per 43.11(a)(2) requirements within 7 business days']"
    }}
]

REQUIREMENTS:
- Each violation must cite a SPECIFIC regulation clause
- Each violation must address ONE distinct issue (do not combine multiple issues)
- Remedies must include: specific action, responsible party, and timeframe
- Use professional audit terminology throughout

If no violations are found, return: []"""

        try:
            response = self.invoke_llm(prompt, system_prompt)
            self._parse_llm_violations(response)
        except Exception as e:
            self.log(f"LLM analysis error: {e}", "warning")
    
    def _parse_llm_violations(self, response: str):
        """Parse LLM response into Violation objects with robust error handling."""
        try:
            # Extract JSON from response
            json_match = re.search(r'\[[\s\S]*\]', response)
            if not json_match:
                return
            
            json_str = json_match.group()
            
            # Clean up common JSON issues from LLM responses
            # Fix unescaped newlines in strings
            json_str = re.sub(r'(?<!\\)\n', '\\n', json_str)
            # Fix unescaped quotes within strings (crude but effective)
            json_str = json_str.replace('\\"', '__ESCAPED_QUOTE__')
            # Fix single quotes used as string delimiters
            json_str = re.sub(r"'([^']*)'(?=\s*[,}\]])", r'"\1"', json_str)
            json_str = json_str.replace('__ESCAPED_QUOTE__', '\\"')
            
            try:
                violations_data = json.loads(json_str)
            except json.JSONDecodeError:
                # Try a more aggressive cleanup
                # Remove control characters
                json_str = re.sub(r'[\x00-\x1f\x7f-\x9f]', ' ', json_str)
                # Try again
                try:
                    violations_data = json.loads(json_str)
                except json.JSONDecodeError as e:
                    self.log(f"Could not parse LLM JSON response: {str(e)[:100]}", "warning")
                    return
            
            for idx, v in enumerate(violations_data):
                if not isinstance(v, dict):
                    continue
                    
                # Get severity safely
                severity_str = str(v.get("severity", "MEDIUM")).upper()
                if severity_str not in ["CRITICAL", "HIGH", "MEDIUM", "LOW"]:
                    severity_str = "MEDIUM"
                
                violation = Violation(
                    violation_id=f"{self.FRAMEWORK_NAME}-{len(self.violations)+1:03d}",
                    framework=self.FRAMEWORK_NAME,
                    severity=Severity[severity_str],
                    section=str(v.get("section", "Unknown"))[:100],
                    title=str(v.get("title", "Violation"))[:200],
                    description=str(v.get("description", ""))[:1000],
                    evidence=str(v.get("evidence", ""))[:600],
                    location=str(v.get("location", "Document")),
                    remedy=str(v.get("remedy", "Review and remediate"))[:600]
                )
                self.violations.append(violation)
                
        except Exception as e:
            self.log(f"Error parsing LLM violations: {e}", "warning")
    
    @abstractmethod
    def _rule_based_checks(self, content: str, documents: list):
        """Perform rule-based compliance checks. Must be implemented."""
        pass
    
    def _add_violation(
        self,
        section: str,
        severity: Severity,
        title: str,
        description: str,
        evidence: str,
        remedy: str,
        location: str = "Document",
        page_num: int = None,
        bbox: tuple = None
    ):
        """Add a violation to the list."""
        violation = Violation(
            violation_id=f"{self.FRAMEWORK_NAME}-{len(self.violations)+1:03d}",
            framework=self.FRAMEWORK_NAME,
            severity=severity,
            section=section,
            title=title,
            description=description,
            evidence=evidence,
            location=location,
            remedy=remedy,
            page_num=page_num,
            bbox=bbox
        )
        self.violations.append(violation)
    
    def _generate_report(self, content: str) -> ComplianceReport:
        """Generate a compliance report from violations."""
        # Count violations by severity
        critical = sum(1 for v in self.violations if v.severity == Severity.CRITICAL)
        high = sum(1 for v in self.violations if v.severity == Severity.HIGH)
        medium = sum(1 for v in self.violations if v.severity == Severity.MEDIUM)
        low = sum(1 for v in self.violations if v.severity == Severity.LOW)
        
        # Calculate score (10 = perfect, deduct for violations)
        score = 10.0
        score -= critical * 2.5
        score -= high * 1.5
        score -= medium * 0.75
        score -= low * 0.25
        score = max(0, min(10, score))
        
        # Determine status
        if score >= 8:
            status = "PASS"
        elif score >= 5:
            status = "WARNING"
        else:
            status = "FAIL"
        
        # Generate summary
        summary = self._generate_summary()
        
        # Generate recommendations
        recommendations = self._generate_recommendations()
        
        return ComplianceReport(
            framework=self.FRAMEWORK_NAME,
            overall_score=round(score, 1),
            status=status,
            total_violations=len(self.violations),
            critical_count=critical,
            high_count=high,
            medium_count=medium,
            low_count=low,
            violations=self.violations,
            summary=summary,
            detailed_findings=self._get_detailed_findings(),
            recommendations=recommendations
        )
    
    def _generate_summary(self) -> str:
        """Generate professional executive summary with audit methodology."""
        if not self.violations:
            return f"""Audit Scope: {self.FRAMEWORK_NAME} Regulatory Compliance Assessment
Audit Date: {self._get_audit_date()}
Methodology: Document review, regulatory cross-reference analysis, and evidence-based assessment

Finding: No {self.FRAMEWORK_NAME} compliance violations were identified during this audit cycle. 
The audited documentation demonstrates conformance with applicable regulatory requirements.

Recommendation: Continue current compliance practices and schedule next periodic review per regulatory requirements."""
        
        critical = sum(1 for v in self.violations if v.severity == Severity.CRITICAL)
        high = sum(1 for v in self.violations if v.severity == Severity.HIGH)
        medium = sum(1 for v in self.violations if v.severity == Severity.MEDIUM)
        low = sum(1 for v in self.violations if v.severity == Severity.LOW)
        
        # Determine overall compliance status
        if critical > 0:
            status_text = "NON-COMPLIANT - Immediate corrective action required"
        elif high > 0:
            status_text = "DEFICIENT - Prompt remediation required within 30 days"
        elif medium > 0:
            status_text = "NEEDS IMPROVEMENT - Scheduled remediation within 60 days"
        else:
            status_text = "SUBSTANTIALLY COMPLIANT - Minor improvements recommended"
        
        summary = f"""Audit Scope: {self.FRAMEWORK_NAME} Regulatory Compliance Assessment
Audit Date: {self._get_audit_date()}
Methodology: Document review, regulatory cross-reference analysis, and evidence-based assessment
Sample Size: All submitted documentation reviewed against applicable {self.FRAMEWORK_NAME} requirements

Compliance Status: {status_text}

Findings Summary:
- Total Violations Identified: {len(self.violations)}
- Critical (Immediate Action): {critical}
- High Priority (30-day remediation): {high}
- Medium Priority (60-day remediation): {medium}
- Low Priority (90-day remediation): {low}

"""
        
        if critical > 0:
            summary += f"URGENT: {critical} critical violation(s) identified requiring immediate corrective action before continued operations. "
        if high > 0:
            summary += f"{high} high-priority finding(s) require management attention and remediation within 30 days. "
        
        return summary.strip()
    
    def _get_audit_date(self) -> str:
        """Get current date for audit report."""
        from datetime import datetime
        return datetime.now().strftime("%Y-%m-%d")
    
    def _generate_recommendations(self) -> List[str]:
        """Generate actionable recommendations with specific steps and timelines."""
        recommendations = []
        
        # Priority-based recommendations
        critical_violations = [v for v in self.violations if v.severity == Severity.CRITICAL]
        high_violations = [v for v in self.violations if v.severity == Severity.HIGH]
        medium_violations = [v for v in self.violations if v.severity == Severity.MEDIUM]
        low_violations = [v for v in self.violations if v.severity == Severity.LOW]
        
        # Critical recommendations - immediate action
        for v in critical_violations:
            recommendations.append(
                f"IMMEDIATE ACTION REQUIRED [{v.section}]: {v.remedy}. "
                f"Responsible party must complete corrective action before resuming affected operations."
            )
        
        # High priority recommendations - 30 days
        for v in high_violations:
            recommendations.append(
                f"HIGH PRIORITY [{v.section}]: {v.remedy}. "
                f"Complete within 30 calendar days. Document corrective action taken."
            )
        
        # Medium priority - grouped by section
        sections_medium = {}
        for v in medium_violations:
            if v.section not in sections_medium:
                sections_medium[v.section] = []
            sections_medium[v.section].append(v)
        
        for section, violations in sections_medium.items():
            recommendations.append(
                f"SCHEDULED REMEDIATION [{section}]: Address {len(violations)} finding(s) "
                f"within 60 calendar days. Implement procedural controls to prevent recurrence."
            )
        
        # Low priority - combined
        if low_violations:
            sections = set(v.section for v in low_violations)
            recommendations.append(
                f"CONTINUOUS IMPROVEMENT: Review and address {len(low_violations)} minor finding(s) "
                f"in sections {', '.join(sections)} within 90 days as part of ongoing compliance program."
            )
        
        # Add general recommendation
        if recommendations:
            recommendations.append(
                "DOCUMENTATION: Maintain records of all corrective actions taken, including dates, "
                "responsible parties, and verification of effectiveness. Retain for regulatory inspection purposes."
            )
        
        return recommendations
    
    def _get_detailed_findings(self) -> Dict[str, Any]:
        """Get detailed findings organized by category."""
        return {
            "by_severity": {
                "critical": [v for v in self.violations if v.severity == Severity.CRITICAL],
                "high": [v for v in self.violations if v.severity == Severity.HIGH],
                "medium": [v for v in self.violations if v.severity == Severity.MEDIUM],
                "low": [v for v in self.violations if v.severity == Severity.LOW]
            }
        }
    
    def _report_to_dict(self, report: ComplianceReport) -> Dict[str, Any]:
        """Convert report to dictionary format."""
        return {
            "framework": report.framework,
            "overall_score": report.overall_score,
            "status": report.status,
            "total_violations": report.total_violations,
            "violation_counts": {
                "critical": report.critical_count,
                "high": report.high_count,
                "medium": report.medium_count,
                "low": report.low_count
            },
            "violations": [
                {
                    "id": v.violation_id,
                    "severity": v.severity.value,
                    "section": v.section,
                    "title": v.title,
                    "description": v.description,
                    "evidence": v.evidence,
                    "location": v.location,
                    "remedy": v.remedy,
                    "page_num": v.page_num,
                    "bbox": v.bbox,
                    "framework": report.framework  # Include framework for annotation tags
                }
                for v in report.violations
            ],
            "summary": report.summary,
            "recommendations": report.recommendations
        }
