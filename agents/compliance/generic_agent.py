"""
Generic Compliance Agent - Handles unknown frameworks with dynamic knowledge acquisition.

SIMPLIFIED FLOW (uses inherited KB from base_compliance):
1. DETECT: If framework unknown, analyze content to identify the compliance framework
2. FETCH: Uses base class _ensure_knowledge_base() for auto-learn
3. ANALYZE: Check document against those rules and generate findings
"""
import json
import re
from datetime import datetime
from typing import Any, Dict, List, Optional
from .base_compliance import BaseComplianceAgent, Severity


class GenericComplianceAgent(BaseComplianceAgent):
    """Agent for handling unknown/unsupported compliance frameworks with dynamic learning.
    
    Simplified to use inherited KB methods from BaseComplianceAgent.
    """
    
    FRAMEWORK_NAME = "GENERIC"
    FRAMEWORK_FULL_NAME = "Generic Compliance Framework"
    
    def __init__(self, framework_name: str = None, **kwargs):
        super().__init__(**kwargs)
        self.detected_framework = framework_name or "Unknown"
        self.FRAMEWORK_NAME = self.detected_framework
        self.FRAMEWORK_FULL_NAME = f"{self.detected_framework} Compliance Framework"
        self.framework_sections = {}
        self.rules_source = "none"  # Track where rules came from: kb, web, llm
    
    @property
    def sections(self) -> Dict[str, str]:
        # Return dynamically fetched sections or defaults
        if self.framework_sections:
            return self.framework_sections
        return {
            "GEN.1": "General Requirements",
            "GEN.2": "Documentation",
            "GEN.3": "Implementation",
            "GEN.4": "Monitoring",
            "GEN.5": "Continuous Improvement",
        }
    
    @property
    def check_prompts(self) -> Dict[str, str]:
        return {
            "general": f"Check for {self.detected_framework} compliance requirements",
        }
    
    def process(self, data: Any) -> Dict[str, Any]:
        """
        Main processing flow:
        1. DETECT framework if unknown
        2. FETCH rules (uses inherited _ensure_knowledge_base with auto-learn)
        3. ANALYZE content against rules
        """
        if isinstance(data, dict):
            content = data.get("combined_content", "")
        else:
            content = str(data)
        
        # STEP 1: DETECT - Identify framework if unknown
        if self.detected_framework in ["Unknown", "General Compliance", "GENERIC"]:
            self.detected_framework = self._detect_framework(content)
            self.FRAMEWORK_NAME = self.detected_framework
            self.FRAMEWORK_FULL_NAME = f"{self.detected_framework} Compliance Framework"
            self.log(f"Detected framework: {self.detected_framework}")
        
        # STEP 2: FETCH - Uses inherited _ensure_knowledge_base() from base
        # This handles: Check KB → Auto-learn from web → Register in ChromaDB
        kb_available = self._ensure_knowledge_base()
        self.rules_source = "kb" if kb_available else "llm"
        self.log(f"KB for {self.detected_framework}: {'available' if kb_available else 'using LLM fallback'}")
        
        # STEP 3: ANALYZE - Process content with standard flow
        return super().process(data)
    
    def _detect_framework(self, content: str) -> str:
        """STEP 1: Detect what compliance framework the document relates to."""
        if not self.llm_provider and not self.llm:
            return "General Compliance"
        
        try:
            prompt = f"""Analyze this document content and identify the SPECIFIC compliance framework or standard it relates to.

DOCUMENT EXCERPT:
{content[:4000]}

Look for mentions of:
- ISO standards (ISO 14001, ISO 9001, ISO 45001, ISO 22000, etc.)
- Industry regulations (SOC 2, COBIT, ITIL, SOX, FISMA, FedRAMP, etc.)
- Environmental standards
- Quality management standards
- Safety standards
- Any other regulatory frameworks

Return ONLY the specific framework name (e.g., "ISO 14001" not just "ISO").
If multiple frameworks, return the primary one.
If you cannot determine, return "General Compliance".

Framework name:"""

            response = self.invoke_llm(
                prompt, 
                "You are a compliance expert. Identify the exact compliance framework from the document."
            )
            
            framework = response.strip().strip('"').strip("'").strip()
            # Clean up common issues
            if len(framework) > 50:  # Too long, probably an explanation
                framework = "General Compliance"
            
            return framework if framework else "General Compliance"
            
        except Exception as e:
            self.log(f"Framework detection error: {e}", "warning")
            return "General Compliance"
    
    def _rule_based_checks(self, content: str, documents: list):
        """Basic rule-based checks - minimal as LLM does the heavy lifting."""
        pass  # Skip rule-based, rely on LLM analysis
    
    def _llm_analysis(self, content: str):
        """STEP 3: Analyze content against fetched rules to find violations.
        
        Uses inherited _get_kb_context() - which auto-learns if KB missing.
        """
        if not self.llm_provider and not self.llm:
            return
        
        try:
            # Get KB context (inherited method handles auto-learn)
            kb_context = self._get_kb_context()
            
            # If KB is available, use it
            if kb_context:
                self.rules_source = "kb"
                rules_section = f"""FRAMEWORK RULES AND REQUIREMENTS (from knowledge base):
{kb_context[:5000]}"""
            else:
                # Fallback: get rules from LLM knowledge
                self.rules_source = "llm"
                rules_section = f"""No stored rules available for {self.detected_framework}.
Use your knowledge of this compliance framework to identify violations."""
            
            prompt = f"""You are a {self.detected_framework} compliance auditor.

{rules_section}

DOCUMENT CONTENT TO AUDIT:
{content[:5000]}

TASK: Analyze the document for compliance violations against the {self.detected_framework} requirements.

For each violation found, provide:
- section: The specific clause/section number from the framework (e.g., "4.1", "A.5.1")
- severity: CRITICAL, HIGH, MEDIUM, or LOW
- title: Brief violation title
- description: What requirement is not met
- evidence: Direct quote or reference from the document
- remedy: Specific action to fix the violation

Return ONLY a valid JSON array:
[
  {{"section": "X.X", "severity": "HIGH", "title": "...", "description": "...", "evidence": "...", "remedy": "..."}}
]

If no violations found, return: []
Be thorough but accurate - only report real violations with evidence."""

            response = self.invoke_llm(
                prompt, 
                f"You are a certified {self.detected_framework} auditor. Find compliance violations."
            )
            
            self._parse_llm_violations(response)
            
        except Exception as e:
            self.log(f"LLM analysis error: {e}", "warning")
    
    def _parse_llm_violations(self, response: str):
        """Parse LLM response into violations."""
        try:
            # Try to extract JSON from response
            json_match = re.search(r'\[[\s\S]*\]', response)
            if json_match:
                violations = json.loads(json_match.group())
                
                for v in violations:
                    severity_map = {
                        "CRITICAL": Severity.CRITICAL,
                        "HIGH": Severity.HIGH,
                        "MEDIUM": Severity.MEDIUM,
                        "LOW": Severity.LOW
                    }
                    
                    self._add_violation(
                        section=str(v.get("section", "GEN.1")),
                        severity=severity_map.get(v.get("severity", "MEDIUM").upper(), Severity.MEDIUM),
                        title=v.get("title", "Compliance Issue"),
                        description=v.get("description", ""),
                        evidence=v.get("evidence", ""),
                        remedy=v.get("remedy", "Review and address this compliance gap.")
                    )
        except json.JSONDecodeError as e:
            self.log(f"Failed to parse violations JSON: {e}", "warning")
        except Exception as e:
            self.log(f"Error parsing violations: {e}", "warning")
    
    def get_rules_source_info(self) -> Dict[str, Any]:
        """Get information about where the rules came from."""
        info = {
            "source": self.rules_source,
            "framework": self.detected_framework
        }
        
        # Use inherited registry if available
        if self._registry and self._registry.is_learned(self.detected_framework):
            framework_info = self._registry.get_framework_info(self.detected_framework)
            if framework_info:
                info["source_url"] = framework_info.get("source_url")
                info["date_learned"] = framework_info.get("date_learned")
                info["keywords"] = framework_info.get("keywords", [])
        
        return info
