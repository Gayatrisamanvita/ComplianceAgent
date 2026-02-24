"""
Controller Agent - Quality control for compliance reports.
"""
from typing import Any, Dict, List
from .base_agent import BaseAgent


class ControllerAgent(BaseAgent):
    """Agent responsible for quality control of compliance reports."""
    
    SYSTEM_PROMPT = """You are a strict compliance audit quality controller. Your job is to rigorously review 
compliance audit reports and ensure they meet high professional standards.

BE STRINGENT. Reject reports that lack proper evidence or actionable recommendations.

Evaluate reports on:
1. Completeness - All required sections present with sufficient detail
2. Accuracy - Violations properly categorized with correct severity levels
3. Evidence Quality - Each finding MUST have specific, verifiable evidence (quotes, file names, line numbers)
4. Remediation Quality - Remedies must be specific, actionable, and implementable (not vague suggestions)
5. Clarity - Professional language, no typos, proper formatting
6. Severity Justification - Critical/High issues must justify their severity rating

REJECT reports if:
- Any violation lacks specific evidence
- Remediation suggestions are vague (e.g., "improve security" is NOT acceptable)
- Severity ratings seem inflated or unjustified
- Summary is too brief or generic

Return a JSON object with:
{
    "approved": true/false,
    "quality_score": 0-10,
    "issues": ["list of issues if any"],
    "feedback": "detailed feedback"
}"""

    def process(self, data: Any) -> Dict[str, Any]:
        """
        Review and validate compliance reports.
        
        Args:
            data: Dictionary containing compliance reports
            
        Returns:
            Quality control results
        """
        reports = data.get("reports", [])
        if not reports:
            return {"approved": False, "reason": "No reports to review"}
        
        results = []
        all_approved = True
        
        for report in reports:
            result = self._validate_report(report)
            results.append(result)
            if not result.get("approved", False):
                all_approved = False
        
        return {
            "all_approved": all_approved,
            "individual_results": results,
            "total_reports": len(reports),
            "approved_count": sum(1 for r in results if r.get("approved")),
        }
    
    def _validate_report(self, report: Dict[str, Any]) -> Dict[str, Any]:
        """Validate a single compliance report."""
        issues = []
        score = 10.0
        
        framework = report.get("framework", "Unknown")
        
        # Check completeness
        required_fields = ["framework", "overall_score", "status", "violations", "summary"]
        for field in required_fields:
            if field not in report:
                issues.append(f"Missing required field: {field}")
                score -= 1.5
        
        # Check violations have required data
        violations = report.get("violations", [])
        for i, v in enumerate(violations):
            required_v = ["severity", "section", "description", "remedy"]
            missing = [f for f in required_v if not v.get(f)]
            if missing:
                issues.append(f"Violation {i+1} missing: {', '.join(missing)}")
                score -= 0.5
        
        # Check for evidence
        violations_without_evidence = sum(1 for v in violations if not v.get("evidence"))
        if violations_without_evidence > 0:
            issues.append(f"{violations_without_evidence} violation(s) lack evidence")
            score -= violations_without_evidence * 0.3
        
        # Check summary quality
        summary = report.get("summary", "")
        if len(summary) < 20:
            issues.append("Summary too brief")
            score -= 1
        
        score = max(0, min(10, score))
        approved = score >= 6.0 and len([i for i in issues if "Missing required" in i]) == 0
        
        return {
            "framework": framework,
            "approved": approved,
            "quality_score": round(score, 1),
            "issues": issues,
            "feedback": self._generate_feedback(issues, score)
        }
    
    def _generate_feedback(self, issues: List[str], score: float) -> str:
        """Generate feedback message."""
        if not issues:
            return "Report meets all quality standards."
        
        if score >= 8:
            return f"Good report with minor issues: {'; '.join(issues)}"
        elif score >= 6:
            return f"Acceptable report. Address: {'; '.join(issues)}"
        else:
            return f"Report needs improvement: {'; '.join(issues)}"
