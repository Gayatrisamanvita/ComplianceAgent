"""
Router Agent - Determines which compliance frameworks apply to the input.
Now with dynamic learning support from ChromaDB registry.
"""
import re
from typing import Any, Dict, List, Set
from collections import Counter

from .base_agent import BaseAgent
import sys
sys.path.append('..')
from config import COMPLIANCE_KEYWORDS, COMPLIANCE_TYPES


class RouterAgent(BaseAgent):
    """Agent responsible for routing documents to appropriate compliance agents.
    
    Enhanced to dynamically include learned frameworks from the compliance registry.
    """
    
    # Base system prompt template - learned frameworks will be injected
    SYSTEM_PROMPT_TEMPLATE = """You are a compliance routing expert. Analyze the document and determine the PRIMARY compliance framework.

IMPORTANT: Each document typically relates to ONE primary framework. Be SPECIFIC and CONSERVATIVE.

KNOWN compliance frameworks:
- HIPAA: ONLY for healthcare/patient data/PHI documents
- GDPR: ONLY for EU data privacy/consent documents  
- OSHA: ONLY for workplace safety/hazard documents
- PCI-DSS: ONLY for payment card/credit card processing documents
- ISO 27001: ONLY for information security management documents
- ISO 14001: ONLY for environmental management/emissions/greenhouse gas documents
- ISO 9001: ONLY for quality management system documents
- NIST: ONLY for federal cybersecurity/government IT documents
- AIRWORTHINESS: ONLY for aviation/aircraft/FAA/DGCA/EASA/CAA/maintenance documents

STRICT RULES:
1. Detect ONLY the most relevant framework - usually just ONE
2. For aviation documents (aircraft, wings, maintenance, AD) → use AIRWORTHINESS only
3. For environmental/emissions documents → use ISO 14001 only  
4. For quality management → use ISO 9001 only
5. Do NOT add ISO to aviation documents
6. Do NOT add multiple frameworks unless document clearly covers multiple areas
7. If unsure, return the single most likely framework

{learned_frameworks_section}

Return ONLY a JSON object:
{{
    "applicable_frameworks": ["PRIMARY_FRAMEWORK"],
    "confidence_scores": {{"PRIMARY_FRAMEWORK": 0.95}},
    "reasoning": "Why this specific framework applies"
}}

Be CONSERVATIVE - one framework is usually enough."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.keywords = dict(COMPLIANCE_KEYWORDS)  # Make a copy
        self._registry = None
        self._learned_frameworks = []
        
        # Load learned frameworks from registry
        self._load_learned_frameworks()
    
    @property
    def registry(self):
        """Lazy-load compliance registry."""
        if self._registry is None:
            try:
                from rag.compliance_registry import ComplianceRegistry
                self._registry = ComplianceRegistry()
            except Exception as e:
                self.log(f"Could not initialize ComplianceRegistry: {e}", "warning")
        return self._registry
    
    def _load_learned_frameworks(self):
        """Load keywords from learned frameworks in ChromaDB registry."""
        if not self.registry:
            return
        
        try:
            learned = self.registry.get_known_frameworks()
            self._learned_frameworks = learned
            
            # Add keywords from each learned framework
            keywords_map = self.registry.get_all_keywords_map()
            for framework, keywords in keywords_map.items():
                if framework not in self.keywords and keywords:
                    self.keywords[framework] = keywords
                    self.log(f"Loaded learned framework: {framework} with {len(keywords)} keywords")
            
        except Exception as e:
            self.log(f"Error loading learned frameworks: {e}", "warning")
    
    def refresh_learned_frameworks(self):
        """Refresh the list of learned frameworks from registry."""
        self._learned_frameworks = []
        self._load_learned_frameworks()
    
    @property
    def system_prompt(self) -> str:
        """Generate system prompt with learned frameworks included."""
        if self._learned_frameworks:
            learned_section = "LEARNED compliance frameworks (from previous audits - rules are in our knowledge base):\n"
            for fw in self._learned_frameworks:
                info = self.registry.get_framework_info(fw) if self.registry else None
                keywords = info.get("keywords", [])[:5] if info else []
                keywords_str = f" (keywords: {', '.join(keywords)})" if keywords else ""
                learned_section += f"- {fw}{keywords_str}\n"
            learned_section += "\nThese frameworks have been previously learned and their rules are stored."
        else:
            learned_section = "No previously learned frameworks yet."
        
        return self.SYSTEM_PROMPT_TEMPLATE.format(
            learned_frameworks_section=learned_section
        )
    
    def process(self, data: Any) -> Dict[str, Any]:
        """
        Analyze content and determine applicable compliance frameworks.
        
        Args:
            data: Dictionary with 'combined_content' key or string content
            
        Returns:
            Dictionary with routing decisions and confidence scores
        """
        if isinstance(data, dict):
            content = data.get("combined_content", "")
        else:
            content = str(data)
        
        # Refresh learned frameworks in case new ones were added
        self.refresh_learned_frameworks()
        
        # Phase 1: Keyword-based detection (includes learned framework keywords)
        keyword_results = self._keyword_detection(content)
        
        # Phase 2: LLM-based classification (with learned frameworks in prompt)
        llm_results = self._llm_classification(content)
        
        # Combine results
        combined_frameworks = self._combine_results(keyword_results, llm_results)
        
        return {
            "applicable_frameworks": combined_frameworks["frameworks"],
            "confidence_scores": combined_frameworks["confidence"],
            "keyword_matches": keyword_results["matches"],
            "llm_reasoning": llm_results.get("reasoning", ""),
            "learned_frameworks_available": self._learned_frameworks,
            "routing_complete": True
        }
    
    def _keyword_detection(self, content: str) -> Dict[str, Any]:
        """Detect compliance frameworks using keyword matching (includes learned keywords)."""
        content_lower = content.lower()
        matches = {}
        scores = {}
        
        for framework, keywords in self.keywords.items():
            matched_keywords = []
            for keyword in keywords:
                # Use word boundaries for more accurate matching
                pattern = r'\b' + re.escape(keyword.lower()) + r'\b'
                count = len(re.findall(pattern, content_lower))
                if count > 0:
                    matched_keywords.extend([keyword] * count)
            
            if matched_keywords:
                matches[framework] = list(set(matched_keywords))
                # Calculate confidence based on number of unique keywords matched
                unique_matches = len(set(matched_keywords))
                total_keywords = len(keywords)
                scores[framework] = min(0.9, unique_matches / total_keywords * 2)
        
        return {
            "matches": matches,
            "scores": scores,
            "detected_frameworks": list(matches.keys())
        }
    
    def _llm_classification(self, content: str) -> Dict[str, Any]:
        """Use LLM to classify content into compliance frameworks."""
        if not self.llm:
            return {"frameworks": [], "confidence": {}, "reasoning": "LLM not available"}
        
        # Truncate content if too long
        max_content_length = 8000
        truncated_content = content[:max_content_length]
        if len(content) > max_content_length:
            truncated_content += "\n\n[Content truncated for analysis...]"
        
        prompt = f"""Analyze the following document content and determine which compliance frameworks apply:

---
{truncated_content}
---

Return your analysis as a JSON object with applicable_frameworks, confidence_scores, and reasoning."""
        
        try:
            # Use dynamic system prompt with learned frameworks
            response = self.invoke_llm(prompt, self.system_prompt)
            
            # Parse the response
            import json
            # Try to extract JSON from the response
            json_match = re.search(r'\{[\s\S]*\}', response)
            if json_match:
                result = json.loads(json_match.group())
                return {
                    "frameworks": result.get("applicable_frameworks", []),
                    "confidence": result.get("confidence_scores", {}),
                    "reasoning": result.get("reasoning", "")
                }
        except Exception as e:
            self.log(f"LLM classification error: {e}", "warning")
        
        return {"frameworks": [], "confidence": {}, "reasoning": "Classification failed"}
    
    def _combine_results(
        self,
        keyword_results: Dict[str, Any],
        llm_results: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Combine keyword and LLM detection results."""
        all_frameworks: Set[str] = set()
        combined_confidence = {}
        
        # Add keyword-detected frameworks
        for framework, score in keyword_results.get("scores", {}).items():
            all_frameworks.add(framework)
            combined_confidence[framework] = score
        
        # Add/update with LLM results - ALLOW ALL frameworks, not just known ones
        for framework in llm_results.get("frameworks", []):
            # Keep original case for specific standards like "ISO 14001"
            framework_normalized = framework.upper() if framework.upper() in COMPLIANCE_TYPES else framework
            all_frameworks.add(framework_normalized)
            llm_score = llm_results.get("confidence", {}).get(framework, 0.7)
            
            if framework_normalized in combined_confidence:
                # Average the scores if both detected
                combined_confidence[framework_normalized] = (
                    combined_confidence[framework_normalized] + llm_score
                ) / 2
            else:
                combined_confidence[framework_normalized] = llm_score
        
        # Filter to only include frameworks above threshold
        threshold = 0.3
        filtered_frameworks = [
            f for f in all_frameworks 
            if combined_confidence.get(f, 0) >= threshold
        ]
        
        # Sort by confidence
        filtered_frameworks.sort(
            key=lambda x: combined_confidence.get(x, 0),
            reverse=True
        )
        
        return {
            "frameworks": filtered_frameworks,
            "confidence": {f: combined_confidence[f] for f in filtered_frameworks}
        }
    
    def get_learned_frameworks_info(self) -> List[Dict[str, Any]]:
        """Get information about all learned frameworks."""
        if not self.registry:
            return []
        
        return [
            self.registry.get_framework_info(fw)
            for fw in self._learned_frameworks
            if self.registry.get_framework_info(fw)
        ]
