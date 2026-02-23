"""
Web Search - DuckDuckGo integration for compliance information with web scraping.
"""
from typing import List, Dict, Any, Optional
import logging
import re

try:
    from duckduckgo_search import DDGS
    HAS_DDGS = True
except ImportError:
    HAS_DDGS = False

try:
    import requests
    from bs4 import BeautifulSoup
    HAS_SCRAPING = True
except ImportError:
    HAS_SCRAPING = False

logger = logging.getLogger(__name__)

# Common compliance websites and patterns
KNOWN_COMPLIANCE_SOURCES = {
    "ISO": "https://www.iso.org",
    "NIST": "https://www.nist.gov",
    "OSHA": "https://www.osha.gov",
    "HIPAA": "https://www.hhs.gov/hipaa",
    "GDPR": "https://gdpr.eu",
    "PCI-DSS": "https://www.pcisecuritystandards.org",
    "SOX": "https://www.sec.gov/spotlight/sarbanes-oxley",
    "SOC2": "https://www.aicpa.org/soc",
    "COBIT": "https://www.isaca.org/resources/cobit",
    "ITIL": "https://www.axelos.com/certifications/itil-service-management",
}


class WebSearcher:
    """Web search for compliance-related information with scraping capabilities."""
    
    def __init__(self):
        self.enabled = HAS_DDGS
        self.scraping_enabled = HAS_SCRAPING
        
        if not self.enabled:
            logger.warning("DuckDuckGo search not available. Install duckduckgo-search.")
        if not self.scraping_enabled:
            logger.warning("Web scraping not available. Install requests and beautifulsoup4.")
        
        # HTTP session for scraping
        self.session = None
        if self.scraping_enabled:
            self.session = requests.Session()
            self.session.headers.update({
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36',
                'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8',
                'Accept-Language': 'en-US,en;q=0.5',
            })
    
    def search(self, query: str, max_results: int = 5) -> List[Dict[str, Any]]:
        """
        Search the web for compliance information.
        
        Args:
            query: Search query
            max_results: Maximum number of results
            
        Returns:
            List of search results with title, link, and snippet
        """
        if not self.enabled:
            return []
        
        try:
            with DDGS() as ddgs:
                results = list(ddgs.text(query, max_results=max_results))
                return [
                    {
                        "title": r.get("title", ""),
                        "link": r.get("href", ""),
                        "snippet": r.get("body", "")
                    }
                    for r in results
                ]
        except Exception as e:
            logger.error(f"Web search error: {e}")
            return []
    
    def search_compliance(self, framework: str, topic: str) -> List[Dict[str, Any]]:
        """Search for specific compliance topic."""
        query = f"{framework} compliance {topic} requirements regulations"
        return self.search(query)
    
    def get_latest_updates(self, framework: str) -> List[Dict[str, Any]]:
        """Get latest updates for a compliance framework."""
        query = f"{framework} compliance updates 2024 changes requirements"
        return self.search(query)
    
    def get_compliance_website_url(self, framework: str, llm=None) -> Optional[str]:
        """
        Get the official website URL for a compliance framework.
        
        Args:
            framework: Name of the compliance framework
            llm: Optional LLM instance for intelligent URL discovery
            
        Returns:
            URL string or None if not found
        """
        framework_upper = framework.upper().strip()
        
        # Check known sources first
        for key, url in KNOWN_COMPLIANCE_SOURCES.items():
            if key in framework_upper:
                return url
        
        # Try web search for official website
        search_query = f"{framework} official website compliance standard"
        results = self.search(search_query, max_results=5)
        
        if results:
            # Prefer .gov, .org, .eu domains
            for result in results:
                link = result.get("link", "")
                if any(tld in link for tld in [".gov", ".org", ".eu", ".int"]):
                    return link
            
            # Fall back to first result
            return results[0].get("link")
        
        # Use LLM if available
        if llm:
            try:
                prompt = f"""What is the official website URL for the {framework} compliance standard or regulation?
                
Return ONLY the URL, nothing else. Example: https://www.example.org
If you don't know the exact URL, return the most authoritative source.

URL:"""
                response = llm.invoke(prompt)
                url = response.content.strip() if hasattr(response, 'content') else str(response).strip()
                
                # Validate it looks like a URL
                if url.startswith("http"):
                    return url
            except Exception as e:
                logger.warning(f"LLM URL discovery failed: {e}")
        
        return None
    
    def scrape_page_content(self, url: str, timeout: int = 30) -> Optional[str]:
        """
        Scrape text content from a web page.
        
        Args:
            url: URL to scrape
            timeout: Request timeout in seconds
            
        Returns:
            Extracted text content or None if failed
        """
        if not self.scraping_enabled or not self.session:
            logger.warning("Web scraping not available")
            return None
        
        try:
            response = self.session.get(url, timeout=timeout)
            response.raise_for_status()
            
            soup = BeautifulSoup(response.text, 'html.parser')
            
            # Remove script and style elements
            for script in soup(["script", "style", "nav", "footer", "header"]):
                script.decompose()
            
            # Get text content
            text = soup.get_text(separator='\n', strip=True)
            
            # Clean up whitespace
            lines = [line.strip() for line in text.splitlines() if line.strip()]
            text = '\n'.join(lines)
            
            return text
            
        except Exception as e:
            logger.error(f"Error scraping {url}: {e}")
            return None
    
    def scrape_compliance_rulebook(
        self, 
        url: str, 
        max_pages: int = 3,
        follow_links: bool = True
    ) -> Dict[str, Any]:
        """
        Scrape the rulebook/constitution from a compliance website.
        
        Args:
            url: Starting URL
            max_pages: Maximum number of pages to scrape
            follow_links: Whether to follow relevant internal links
            
        Returns:
            Dictionary with scraped content and metadata
        """
        if not self.scraping_enabled:
            return {"success": False, "error": "Scraping not available"}
        
        result = {
            "success": False,
            "source_url": url,
            "content": "",
            "pages_scraped": 0,
            "links_found": []
        }
        
        try:
            # Scrape main page
            main_content = self.scrape_page_content(url)
            if not main_content:
                result["error"] = "Failed to scrape main page"
                return result
            
            all_content = [f"=== Source: {url} ===\n{main_content}"]
            result["pages_scraped"] = 1
            
            # Optionally follow relevant links
            if follow_links and max_pages > 1:
                links = self._find_relevant_links(url, main_content)
                result["links_found"] = links[:5]  # Store top 5 links
                
                for link in links[:max_pages - 1]:
                    page_content = self.scrape_page_content(link)
                    if page_content:
                        all_content.append(f"\n\n=== Source: {link} ===\n{page_content}")
                        result["pages_scraped"] += 1
            
            result["content"] = "\n\n".join(all_content)
            result["success"] = True
            
        except Exception as e:
            logger.error(f"Error scraping rulebook from {url}: {e}")
            result["error"] = str(e)
        
        return result
    
    def _find_relevant_links(self, base_url: str, page_content: str) -> List[str]:
        """Find relevant links to follow on a page."""
        if not self.scraping_enabled or not self.session:
            return []
        
        try:
            from urllib.parse import urljoin, urlparse
            
            response = self.session.get(base_url, timeout=30)
            soup = BeautifulSoup(response.text, 'html.parser')
            
            # Keywords that indicate compliance-related content
            relevant_keywords = [
                'requirement', 'regulation', 'standard', 'guideline', 'rule',
                'compliance', 'clause', 'section', 'article', 'policy',
                'checklist', 'framework', 'control', 'annex', 'appendix'
            ]
            
            base_domain = urlparse(base_url).netloc
            relevant_links = []
            
            for a_tag in soup.find_all('a', href=True):
                href = a_tag.get('href', '')
                text = a_tag.get_text(strip=True).lower()
                
                # Skip empty, anchors, and external links
                if not href or href.startswith('#') or href.startswith('mailto:'):
                    continue
                
                full_url = urljoin(base_url, href)
                
                # Only follow same-domain links
                if urlparse(full_url).netloc != base_domain:
                    continue
                
                # Check if link text contains relevant keywords
                if any(kw in text for kw in relevant_keywords):
                    if full_url not in relevant_links:
                        relevant_links.append(full_url)
            
            return relevant_links[:10]  # Limit to 10 most relevant
            
        except Exception as e:
            logger.warning(f"Error finding links: {e}")
            return []
    
    def fetch_framework_rules(
        self, 
        framework: str, 
        llm=None,
        max_content_length: int = 50000
    ) -> Dict[str, Any]:
        """
        Full flow: get URL, scrape content, return structured rules.
        
        Args:
            framework: Name of the compliance framework
            llm: LLM instance for URL discovery and content processing
            max_content_length: Maximum content length to return
            
        Returns:
            Dictionary with success status, content, and metadata
        """
        result = {
            "success": False,
            "framework": framework,
            "source_url": None,
            "rules_content": "",
            "keywords": [],
            "error": None
        }
        
        # Step 1: Find the official website
        url = self.get_compliance_website_url(framework, llm)
        if not url:
            result["error"] = f"Could not find official website for {framework}"
            return result
        
        result["source_url"] = url
        logger.info(f"Found source URL for {framework}: {url}")
        
        # Step 2: Scrape the rulebook
        scrape_result = self.scrape_compliance_rulebook(url)
        if not scrape_result.get("success"):
            result["error"] = scrape_result.get("error", "Scraping failed")
            return result
        
        content = scrape_result.get("content", "")
        
        # Truncate if too long
        if len(content) > max_content_length:
            content = content[:max_content_length] + "\n\n[Content truncated...]"
        
        result["rules_content"] = content
        result["pages_scraped"] = scrape_result.get("pages_scraped", 0)
        
        # Step 3: Extract keywords using LLM if available
        if llm and content:
            keywords = self._extract_keywords_with_llm(framework, content, llm)
            result["keywords"] = keywords
        
        result["success"] = True
        return result
    
    def _extract_keywords_with_llm(
        self, 
        framework: str, 
        content: str, 
        llm
    ) -> List[str]:
        """Extract routing keywords from content using LLM."""
        try:
            prompt = f"""Analyze this {framework} compliance content and extract 10-15 keywords 
that would help identify documents related to this compliance framework.

Content excerpt:
{content[:3000]}

Return ONLY a comma-separated list of keywords, nothing else.
Example: keyword1, keyword2, keyword3

Keywords:"""
            
            response = llm.invoke(prompt)
            keywords_text = response.content.strip() if hasattr(response, 'content') else str(response).strip()
            
            # Parse comma-separated keywords
            keywords = [kw.strip().lower() for kw in keywords_text.split(',')]
            keywords = [kw for kw in keywords if kw and len(kw) > 2]
            
            return keywords[:15]
            
        except Exception as e:
            logger.warning(f"Keyword extraction failed: {e}")
            return []
    
    def search_and_summarize_rules(
        self, 
        framework: str, 
        llm=None
    ) -> str:
        """
        Search web for framework rules and summarize them.
        Fallback when scraping fails.
        
        Args:
            framework: Compliance framework name
            llm: LLM for summarization
            
        Returns:
            Summarized rules content
        """
        # Search for multiple aspects
        queries = [
            f"{framework} compliance requirements checklist",
            f"{framework} key regulations and clauses",
            f"{framework} common violations and penalties"
        ]
        
        all_snippets = []
        for query in queries:
            results = self.search(query, max_results=3)
            for r in results:
                snippet = r.get("snippet", "")
                if snippet:
                    all_snippets.append(snippet)
        
        if not all_snippets:
            return f"No web information found for {framework}"
        
        combined = "\n\n".join(all_snippets)
        
        # Use LLM to organize if available
        if llm:
            try:
                prompt = f"""Based on these web search results about {framework} compliance, 
create a structured summary of the key requirements:

{combined}

Format as:
## {framework} Overview
Brief description

## Key Requirements
1. Requirement 1
2. Requirement 2
...

## Common Violations
- Violation 1
- Violation 2
...

Summary:"""
                response = llm.invoke(prompt)
                return response.content if hasattr(response, 'content') else str(response)
            except Exception as e:
                logger.warning(f"LLM summarization failed: {e}")
        
        return combined

