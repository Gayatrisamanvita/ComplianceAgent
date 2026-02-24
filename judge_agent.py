"""
Judge Agent - Final validation and scoring of audit reports.

Two distinct evaluations:
1. REPORT QUALITY - Is the audit report valid, well-structured, complete? (LLM evaluates)
2. COMPLIANCE STATUS - Does the document meet compliance requirements? (Derived from violations)
"""
import json
import re
from typing import Any, Dict, List
from .base_agent import BaseAgent


class JudgeAgent(BaseAgent):
    """Agent for final validation and judgment of compliance audit."""
    
    # System prompt for REPORT QUALITY evaluation (not compliance)
    SYSTEM_PROMPT = """You are a REPORT QUALITY REVIEWER. Your job is to validate that the audit report is well-structured and complete.

Evaluate the REPORT itself (not the document's compliance status):
1. COMPLETENESS - Does the report have: summary, violations list, severity ratings, remediation steps?
2. CLARITY - Is the report readable and well-organized?
3. PROFESSIONALISM - Is it written in proper audit report format?
4. ACTIONABILITY - Are there clear recommendations for each violation?

Scoring (for REPORT QUALITY only):
- 9-10: Excellent report - all sections complete, clear, actionable
- 7-8: Good report with minor formatting issues
- 5-6: Acceptable report, missing some sections
- 0-4: Poor report, major issues

Return a JSON object with:
{
    "report_quality_score": 0-10,
    "report_valid": true/false,
    "validation_notes": "assessment of report quality",
    "missing_sections": []
}"""

    def process(self, data: Any) -> Dict[str, Any]:
        """
        Perform dual evaluation:
        1. Report Quality - LLM evaluates if the report is well-structured
        2. Compliance Status - Derived from violation counts (not LLM opinion)
        """
        reports = data.get("reports", [])
        
        if not reports:
            return {
                "approved": False,
                "report_valid": False,
                "compliance_score": 0,
                "compliance_status": "FAIL",
                "reason": "No reports to judge"
            }
        
        # === COMPLIANCE STATUS (derived from violations - NOT LLM) ===
        scores = [r.get("overall_score", 0) for r in reports]
        compliance_avg = sum(scores) / len(scores) if scores else 0
        
        total_critical = sum(r.get("violation_counts", {}).get("critical", 0) for r in reports)
        total_high = sum(r.get("violation_counts", {}).get("high", 0) for r in reports)
        total_medium = sum(r.get("violation_counts", {}).get("medium", 0) for r in reports)
        total_low = sum(r.get("violation_counts", {}).get("low", 0) for r in reports)
        
        # Compliance status based on violations (deterministic, not LLM)
        if total_critical > 0:
            compliance_status = "FAIL"
            compliance_score = min(compliance_avg, 3.0)
        elif total_high >= 3:
            compliance_status = "FAIL"
            compliance_score = min(compliance_avg, 4.0)
        elif total_high > 0 or compliance_avg < 7:
            compliance_status = "WARNING"
            compliance_score = compliance_avg
        else:
            compliance_status = "PASS"
            compliance_score = compliance_avg
        
        # approved = compliance passes (no critical, score >= 6)
        approved = (total_critical == 0 and compliance_avg >= 6)
        
        # === REPORT QUALITY (LLM evaluates the report structure) ===
        report_assessment = self._llm_assessment(reports) if self.llm else {}
        report_quality_score = report_assessment.get("report_quality_score", 8)
        report_valid = report_assessment.get("report_valid", True)
        
        # Cross-framework analysis
        cross_issues = self._identify_cross_framework_issues(reports)
        
        return {
            # Compliance status (from violations - deterministic)
            "approved": approved,
            "compliance_score": round(compliance_score, 1),
            "compliance_status": compliance_status,
            
            # For backwards compatibility
            "final_score": round(compliance_score, 1),
            "final_status": compliance_status,
            
            # Report quality (from LLM)
            "report_valid": report_valid,
            "report_quality_score": report_quality_score,
            
            # Details
            "compliance_avg_score": round(compliance_avg, 1),
            "framework_scores": {r.get("framework"): r.get("overall_score") for r in reports},
            "total_violations": {
                "critical": total_critical,
                "high": total_high,
                "medium": total_medium,
                "low": total_low,
                "total": total_critical + total_high + total_medium + total_low
            },
            "cross_framework_issues": cross_issues,
            "validation_notes": report_assessment.get("validation_notes", self._generate_notes(reports)),
            "recommendations": self._consolidate_recommendations(reports)
        }
    
    def _llm_assessment(self, reports: List[Dict]) -> Dict:
        """Use external LLM-as-Judge API for assessment, with fallback to internal LLM."""
        # Import config for external judge settings
        try:
            from config import (
                EXTERNAL_JUDGE_URL, 
                EXTERNAL_JUDGE_API_KEY, 
                EXTERNAL_JUDGE_TIMEOUT,
                USE_EXTERNAL_JUDGE
            )
        except ImportError:
            USE_EXTERNAL_JUDGE = False
            EXTERNAL_JUDGE_URL = "http://localhost:8000/api/v1/evaluate"
            EXTERNAL_JUDGE_API_KEY = ""
            EXTERNAL_JUDGE_TIMEOUT = 10
        
        # Try external judge first if enabled
        if USE_EXTERNAL_JUDGE:
            external_result = self._call_external_judge(reports, EXTERNAL_JUDGE_URL, EXTERNAL_JUDGE_API_KEY, EXTERNAL_JUDGE_TIMEOUT)
            if external_result:
                return external_result
        
        # Fallback to internal LLM
        return self._internal_llm_assessment(reports)
    
    def _call_external_judge(self, reports: List[Dict], url: str, api_key: str, timeout: int) -> Dict:
        """Call the external LLM-as-Judge webapp API with report content only.
        
        Note: External judge evaluates REPORT QUALITY only, NOT compliance status.
        Compliance status is derived from violations (deterministic).
        """
        import requests
        
        try:
            # Build comprehensive report content for the judge
            full_report_content = self._build_full_report_text(reports)
            
            # Build request payload
            # Note: The external judge API requires a 'prompt' field for validation
            # We use a minimal prompt since we're evaluating the report itself
            payload = {
                "prompt": "Evaluate this compliance audit report for quality",
                "response": full_report_content,
                "agent_id": "compliance_audit_agent",
                "template": "standard"
            }
            
            # Add API key header if provided
            headers = {"Content-Type": "application/json"}
            if api_key:
                headers["X-API-Key"] = api_key
            
            self.log(f"[DEBUG] Calling external judge at {url} for REPORT QUALITY evaluation...", "info")
            
            # Make the API call
            resp = requests.post(url, json=payload, headers=headers, timeout=timeout)
            
            if resp.status_code == 200:
                result = resp.json()
                
                # Map external judge response to REPORT QUALITY format only
                verdict = result.get("verdict", "PASS")
                metrics = result.get("metrics", {})
                overall_percent = metrics.get("overall_percent", 70)
                issues = result.get("issues", [])
                
                # Convert percentage to 0-10 score for REPORT QUALITY
                report_quality_score = overall_percent / 10.0
                
                # Build validation notes from issues
                if issues:
                    validation_notes = f"External Judge Feedback: {'; '.join(issues[:3])}"
                else:
                    validation_notes = f"External Judge: Report quality score {report_quality_score:.1f}/10 - {verdict}"
                
                self.log(f"[DEBUG] External judge returned report quality: {verdict}, score={report_quality_score:.1f}", "info")
                
                # Return ONLY report quality fields
                # DO NOT return 'approved' or 'compliance_score' - those are derived from violations
                return {
                    "report_quality_score": round(report_quality_score, 1),
                    "report_valid": verdict == "PASS" or report_quality_score >= 5,
                    "validation_notes": validation_notes,
                    "external_judge_used": True,
                    "missing_sections": issues[:5] if issues else []
                }
            else:
                self.log(f"[WARNING] External judge returned status {resp.status_code}: {resp.text[:200]}", "warning")
                return None
                
        except requests.exceptions.ConnectionError:
            self.log("[WARNING] External judge unavailable (connection refused), using internal LLM", "warning")
            return None
        except requests.exceptions.Timeout:
            self.log("[WARNING] External judge timeout, using internal LLM", "warning")
            return None
        except Exception as e:
            self.log(f"[WARNING] External judge error: {e}, using internal LLM", "warning")
            return None
    
    def _internal_llm_assessment(self, reports: List[Dict]) -> Dict:
        """Use internal LLM for assessment (fallback)."""
        try:
            reports_summary = json.dumps([
                {
                    "framework": r.get("framework"),
                    "score": r.get("overall_score"),
                    "violations": len(r.get("violations", [])),
                    "summary": r.get("summary")
                }
                for r in reports
            ], indent=2)
            
            prompt = f"""Review these compliance audit results and provide your assessment:

{reports_summary}

Provide your judgment as JSON with final_score, final_status, and validation_notes."""

            response = self.invoke_llm(prompt, self.SYSTEM_PROMPT)
            
            json_match = re.search(r'\{[\s\S]*\}', response)
            if json_match:
                return json.loads(json_match.group())
        except Exception as e:
            self.log(f"LLM assessment error: {e}", "warning")
        
        return {}
    
    def _identify_cross_framework_issues(self, reports: List[Dict]) -> List[str]:
        """Identify issues that span multiple frameworks."""
        issues = []
        
        # Check for common violation patterns
        all_violations = []
        for report in reports:
            for v in report.get("violations", []):
                all_violations.append({
                    "framework": report.get("framework"),
                    "title": v.get("title", ""),
                    "severity": v.get("severity", ""),
                })
        
        # Check for encryption issues across frameworks
        encryption_issues = [v for v in all_violations if "encrypt" in v.get("title", "").lower()]
        if len(encryption_issues) > 1:
            frameworks = list(set(v["framework"] for v in encryption_issues))
            issues.append(f"Encryption deficiencies found across {', '.join(frameworks)}")
        
        # Check for access control issues
        access_issues = [v for v in all_violations if "access" in v.get("title", "").lower()]
        if len(access_issues) > 1:
            frameworks = list(set(v["framework"] for v in access_issues))
            issues.append(f"Access control issues across {', '.join(frameworks)}")
        
        return issues
    
    def _build_full_report_text(self, reports: List[Dict]) -> str:
        """Build comprehensive full-text report content for the LLM-as-Judge.
        
        This creates a detailed markdown-formatted report including:
        - Executive summary
        - All violations with full details
        - Severity breakdown
        - Recommendations
        - Overall compliance assessment
        """
        sections = []
        
        # Title and metadata
        sections.append("# COMPLIANCE AUDIT REPORT")
        sections.append(f"**Report Generated**: {self._get_timestamp()}")
        sections.append(f"**Frameworks Assessed**: {len(reports)}")
        sections.append("")
        
        for report in reports:
            framework = report.get("framework", "Unknown")
            overall_score = report.get("overall_score", 0)
            summary = report.get("summary", "No summary available.")
            violations = report.get("violations", [])
            recommendations = report.get("recommendations", [])
            violation_counts = report.get("violation_counts", {})
            
            # Framework section header
            sections.append(f"## {framework} Compliance Assessment")
            sections.append(f"**Overall Score**: {overall_score}/10")
            sections.append("")
            
            # Executive Summary
            sections.append("### Executive Summary")
            sections.append(summary)
            sections.append("")
            
            # Violation Statistics
            sections.append("### Violation Statistics")
            sections.append(f"- **Critical**: {violation_counts.get('critical', 0)}")
            sections.append(f"- **High**: {violation_counts.get('high', 0)}")
            sections.append(f"- **Medium**: {violation_counts.get('medium', 0)}")
            sections.append(f"- **Low**: {violation_counts.get('low', 0)}")
            sections.append(f"- **Total Violations**: {len(violations)}")
            sections.append("")
            
            # Detailed Violations
            if violations:
                sections.append("### Detailed Violations")
                for i, violation in enumerate(violations, 1):
                    severity = violation.get("severity", "Unknown").upper()
                    title = violation.get("title", "Untitled Violation")
                    description = violation.get("description", "No description provided.")
                    regulation = violation.get("regulation", "")
                    evidence = violation.get("evidence", "")
                    remediation = violation.get("remediation", "")
                    
                    sections.append(f"#### Violation {i}: {title}")
                    sections.append(f"**Severity**: {severity}")
                    if regulation:
                        sections.append(f"**Regulation**: {regulation}")
                    sections.append(f"**Description**: {description}")
                    if evidence:
                        sections.append(f"**Evidence**: {evidence}")
                    if remediation:
                        sections.append(f"**Recommended Remediation**: {remediation}")
                    sections.append("")
            else:
                sections.append("### Violations")
                sections.append("No violations found for this framework.")
                sections.append("")
            
            # Recommendations
            if recommendations:
                sections.append("### Recommendations")
                for i, rec in enumerate(recommendations, 1):
                    sections.append(f"{i}. {rec}")
                sections.append("")
            
            sections.append("---")
            sections.append("")
        
        # Overall Summary
        total_violations = sum(len(r.get("violations", [])) for r in reports)
        avg_score = sum(r.get("overall_score", 0) for r in reports) / len(reports) if reports else 0
        
        sections.append("## Overall Compliance Summary")
        sections.append(f"- **Frameworks Assessed**: {len(reports)}")
        sections.append(f"- **Total Violations Found**: {total_violations}")
        sections.append(f"- **Average Compliance Score**: {avg_score:.1f}/10")
        
        # Determine overall status
        critical_count = sum(r.get("violation_counts", {}).get("critical", 0) for r in reports)
        if critical_count > 0:
            sections.append(f"- **Status**: CRITICAL - {critical_count} critical issue(s) require immediate attention")
        elif avg_score >= 7:
            sections.append("- **Status**: COMPLIANT - Minor issues only")
        elif avg_score >= 5:
            sections.append("- **Status**: NEEDS IMPROVEMENT - Several issues require attention")
        else:
            sections.append("- **Status**: NON-COMPLIANT - Significant remediation required")
        
        return "\n".join(sections)
    
    def _get_timestamp(self) -> str:
        """Get current timestamp for report."""
        from datetime import datetime
        return datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    def _generate_notes(self, reports: List[Dict]) -> str:
        """Generate validation notes."""
        frameworks = [r.get("framework") for r in reports]
        avg_score = sum(r.get("overall_score", 0) for r in reports) / len(reports)
        
        return f"Reviewed {len(reports)} framework(s): {', '.join(frameworks)}. Average score: {avg_score:.1f}/10."
    
    def _consolidate_recommendations(self, reports: List[Dict]) -> List[str]:
        """Consolidate recommendations from all reports."""
        all_recs = []
        for report in reports:
            framework = report.get("framework", "")
            for rec in report.get("recommendations", []):
                all_recs.append(f"[{framework}] {rec}")
        return all_recs[:10]  # Top 10 recommendations
