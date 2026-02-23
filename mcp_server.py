"""
MCP (Model Context Protocol) Server for Compliance Audit Agent.
Uses FastMCP for Claude Desktop integration.
"""

import sys
import logging
import traceback
import os

# Setup logging to stderr (stdout is for MCP protocol)
logging.basicConfig(
    level=logging.INFO, 
    stream=sys.stderr,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Add parent directory to path for imports
sys.path.insert(0, '.')

# Import FastMCP
try:
    from mcp.server.fastmcp import FastMCP
except ImportError:
    try:
        from fastmcp import FastMCP
    except ImportError:
        logger.error("FastMCP not installed. Install with: uv add fastmcp")
        sys.exit(1)

# Create FastMCP server
mcp = FastMCP("compliance-audit-agent")


def get_api_key():
    """Get the API key from environment."""
    import config
    return getattr(config, 'NVIDIA_API_KEY', os.environ.get('NVIDIA_API_KEY', ''))


def detect_frameworks(content: str) -> list:
    """Detect applicable frameworks based on content keywords."""
    content_lower = content.lower()
    detected = []
    
    # Healthcare/HIPAA
    if any(kw in content_lower for kw in ["patient", "medical", "health", "doctor", "diagnosis", "treatment", "hospital", "prescription", "phi", "protected health"]):
        detected.append("HIPAA")
    
    # Privacy/GDPR
    if any(kw in content_lower for kw in ["personal data", "privacy", "consent", "data protection", "gdpr", "personal information", "data subject", "right to erasure", "data controller"]):
        detected.append("GDPR")
    
    # PCI
    if any(kw in content_lower for kw in ["credit card", "payment", "cardholder", "pci", "transaction", "cvv", "card number"]):
        detected.append("PCI-DSS")
    
    # OSHA
    if any(kw in content_lower for kw in ["workplace safety", "osha", "hazard", "ppe", "injury", "occupational"]):
        detected.append("OSHA")
    
    # Aviation
    if any(kw in content_lower for kw in ["aircraft", "airworthiness", "faa", "easa", "dgca", "aviation", "maintenance", "flight"]):
        detected.append("AIRWORTHINESS")
    
    # ISO
    if any(kw in content_lower for kw in ["iso 27001", "iso 14001", "iso 9001", "iso", "quality management", "environmental management"]):
        detected.append("ISO")
    
    # Default to GDPR for general privacy/policy content
    if not detected:
        detected = ["GDPR"]
    
    return detected


@mcp.tool()
def compliance_audit(
    content: str,
    content_type: str = "text",
    frameworks: list[str] = None
) -> str:
    """
    Perform a comprehensive compliance audit on documents, images, or text content.
    
    Supports multiple regulatory frameworks:
    - HIPAA: Healthcare privacy and security
    - GDPR: EU data protection
    - OSHA: Workplace safety
    - PCI-DSS: Payment card security
    - AIRWORTHINESS: Aviation maintenance (FAA/EASA/DGCA)
    - NIST: Cybersecurity framework
    - ISO: Quality management
    
    Args:
        content: Text content to audit OR base64-encoded document/image
        content_type: Type of content (text, pdf, docx, image, url)
        frameworks: Specific frameworks to check. Use ['auto'] for automatic detection.
    
    Returns:
        Audit results with violations, scores, and recommendations
    """
    if frameworks is None:
        frameworks = ["auto"]
    
    logger.info(f"compliance_audit called: type={content_type}, frameworks={frameworks}, content_len={len(content)}")
    
    try:
        from agents.compliance import get_compliance_agent
        from agents.judge_agent import JudgeAgent
        
        api_key = get_api_key()
        
        # Detect frameworks if auto
        if frameworks == ["auto"] or "auto" in frameworks:
            logger.info("Auto-detecting frameworks...")
            detected_frameworks = detect_frameworks(content)
        else:
            detected_frameworks = frameworks
        
        logger.info(f"Using frameworks: {detected_frameworks}")
        
        # Create parsed document structure (mimics InputParserAgent output)
        parsed = {
            "combined_content": content,
            "documents": [{
                "content": content,
                "filename": "mcp_input.txt",
                "file_type": "txt",
                "text_blocks": [],
                "tables": [],
                "images": [],
                "metadata": {}
            }]
        }
        
        # Run compliance agents for each framework
        all_reports = []
        for framework in detected_frameworks:
            logger.info(f"Running {framework} agent...")
            agent = get_compliance_agent(framework, api_key=api_key)
            report = agent.process(parsed)
            report['source_file'] = 'mcp_input.txt'
            all_reports.append(report)
            logger.info(f"{framework} audit complete: score={report.get('overall_score', 'N/A')}")
        
        # Run Judge agent
        logger.info("Running Judge agent...")
        judge = JudgeAgent(api_key=api_key)
        judge_input = {"reports": all_reports}
        judgment = judge.process(judge_input)
        logger.info(f"Judge complete: approved={judgment.get('approved', 'N/A')}")
        
        # Format response
        response_parts = ["## Compliance Audit Results\n"]
        
        # Summary
        overall_score = judgment.get("compliance_score", judgment.get("final_score", 0))
        status = judgment.get("compliance_status", judgment.get("final_status", "PENDING"))
        approved = judgment.get("approved", False)
        
        response_parts.append(f"**Overall Score:** {overall_score}/10")
        response_parts.append(f"**Status:** {status}")
        response_parts.append(f"**Approved:** {'✅ Yes' if approved else '❌ No'}")
        response_parts.append("")
        
        # Framework results
        response_parts.append("### Framework Results")
        for report in all_reports:
            fw = report.get("framework", "Unknown")
            score = report.get("overall_score", 0)
            status_fw = report.get("status", "Unknown")
            response_parts.append(f"- **{fw}:** {score}/10 ({status_fw})")
        response_parts.append("")
        
        # Violations
        response_parts.append("### Violations Found")
        total_critical = 0
        total_high = 0
        total_medium = 0
        total_low = 0
        
        for report in all_reports:
            violations = report.get("violations", [])
            for v in violations:
                sev = v.get("severity", "Low").upper()
                if sev == "CRITICAL":
                    total_critical += 1
                elif sev == "HIGH":
                    total_high += 1
                elif sev == "MEDIUM":
                    total_medium += 1
                else:
                    total_low += 1
        
        response_parts.append(f"- 🔴 Critical: {total_critical}")
        response_parts.append(f"- 🟠 High: {total_high}")
        response_parts.append(f"- 🟡 Medium: {total_medium}")
        response_parts.append(f"- 🟢 Low: {total_low}")
        response_parts.append("")
        
        # Top violations details
        if any(report.get("violations") for report in all_reports):
            response_parts.append("### Top Issues")
            issue_count = 0
            for report in all_reports:
                for v in report.get("violations", []):
                    if issue_count >= 5:
                        break
                    desc = v.get("description", "No description")[:200]
                    sev = v.get("severity", "Low")
                    response_parts.append(f"{issue_count + 1}. **[{sev}]** {desc}")
                    issue_count += 1
                if issue_count >= 5:
                    break
            response_parts.append("")
        
        # Recommendations
        recommendations = judgment.get("recommendations", [])
        if recommendations:
            response_parts.append("### Recommendations")
            for i, rec in enumerate(recommendations[:5], 1):
                response_parts.append(f"{i}. {rec}")
            response_parts.append("")
        
        # Judge notes
        notes = judgment.get("validation_notes", judgment.get("feedback", ""))
        if notes:
            response_parts.append("### Auditor Notes")
            response_parts.append(notes[:500])
        
        result_text = "\n".join(response_parts)
        logger.info(f"Returning result ({len(result_text)} chars)")
        return result_text
        
    except Exception as e:
        error_msg = f"Audit failed: {str(e)}"
        logger.error(error_msg)
        logger.error(traceback.format_exc())
        return error_msg


@mcp.tool()
def list_frameworks() -> str:
    """
    List all supported compliance frameworks.
    
    Returns:
        List of supported frameworks with descriptions
    """
    frameworks = """## Supported Compliance Frameworks

| Framework | Description |
|-----------|-------------|
| **HIPAA** | Health Insurance Portability and Accountability Act - US healthcare privacy |
| **GDPR** | General Data Protection Regulation - EU data protection |
| **PCI-DSS** | Payment Card Industry Data Security Standard |
| **OSHA** | Occupational Safety and Health Administration - Workplace safety |
| **AIRWORTHINESS** | Aviation safety standards (FAA/EASA/DGCA) |
| **ISO 27001** | Information Security Management |
| **ISO 14001** | Environmental Management |
| **ISO 9001** | Quality Management |
| **NIST** | Cybersecurity Framework |

Use `compliance_audit` with `frameworks: ["auto"]` for automatic detection, or specify frameworks like `frameworks: ["HIPAA", "GDPR"]`.
"""
    return frameworks


if __name__ == "__main__":
    logger.info("Starting Compliance Audit MCP Server...")
    mcp.run()
