"""
Compliance Registry - Tracks learned compliance frameworks in ChromaDB.

This module provides a registry for dynamically learned compliance frameworks,
allowing the system to remember frameworks discovered through web scraping
and use them in future audits without re-scraping.
"""
import json
import logging
import os
from typing import List, Dict, Any, Optional
from datetime import datetime
from pathlib import Path

# Fix PyTorch 2.x meta tensor issues
os.environ.setdefault("TORCH_COMPILE_BACKEND", "eager")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from langchain_community.vectorstores import Chroma

# Try new import first, fallback to old
try:
    from langchain_huggingface import HuggingFaceEmbeddings
except ImportError:
    from langchain_community.embeddings import HuggingFaceEmbeddings

import sys
sys.path.append('..')
from config import CHROMA_PERSIST_DIR

logger = logging.getLogger(__name__)


class ComplianceRegistry:
    """Registry to track learned compliance frameworks in ChromaDB."""
    
    COLLECTION_NAME = "compliance_registry"
    
    def __init__(self, persist_dir: Path = CHROMA_PERSIST_DIR):
        self.persist_dir = persist_dir
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize embeddings with error handling for PyTorch 2.x
        self.embeddings = None
        try:
            self.embeddings = HuggingFaceEmbeddings(
                model_name="sentence-transformers/all-MiniLM-L6-v2",
                model_kwargs={'device': 'cpu', 'trust_remote_code': True},
                encode_kwargs={'normalize_embeddings': True}
            )
        except Exception as e:
            logger.warning(f"Failed to initialize embeddings with kwargs: {e}")
            # Fallback to basic initialization
            try:
                self.embeddings = HuggingFaceEmbeddings(
                    model_name="sentence-transformers/all-MiniLM-L6-v2"
                )
            except Exception as e2:
                logger.error(f"Embeddings initialization failed: {e2}")
                # Don't raise - allow registry to work without embeddings
        
        # Registry storage path
        self.registry_path = self.persist_dir / "registry_metadata.json"
        
        # Load or create registry metadata
        self._load_registry()
    
    def _load_registry(self):
        """Load registry metadata from JSON file."""
        if self.registry_path.exists():
            try:
                with open(self.registry_path, 'r') as f:
                    self.registry = json.load(f)
            except Exception as e:
                logger.warning(f"Could not load registry: {e}")
                self.registry = {"frameworks": {}}
        else:
            self.registry = {"frameworks": {}}
    
    def _save_registry(self):
        """Save registry metadata to JSON file."""
        try:
            with open(self.registry_path, 'w') as f:
                json.dump(self.registry, f, indent=2, default=str)
        except Exception as e:
            logger.error(f"Could not save registry: {e}")
    
    def register_compliance(
        self, 
        framework: str, 
        source_url: Optional[str] = None,
        keywords: List[str] = None,
        description: str = "",
        metadata: Dict[str, Any] = None
    ) -> bool:
        """
        Register a new learned compliance framework.
        
        Args:
            framework: Name of the compliance framework (e.g., "ISO 14001")
            source_url: URL where rules were scraped from
            keywords: Keywords for router detection
            description: Brief description of the framework
            metadata: Additional metadata
            
        Returns:
            True if registered successfully, False otherwise
        """
        try:
            framework_key = framework.upper().strip()
            
            self.registry["frameworks"][framework_key] = {
                "name": framework,
                "normalized_name": framework_key,
                "source_url": source_url,
                "keywords": keywords or [],
                "description": description,
                "date_learned": datetime.now().isoformat(),
                "last_updated": datetime.now().isoformat(),
                "metadata": metadata or {}
            }
            
            self._save_registry()
            logger.info(f"Registered compliance framework: {framework}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to register framework {framework}: {e}")
            return False
    
    def update_keywords(self, framework: str, keywords: List[str]) -> bool:
        """Update keywords for an existing framework."""
        framework_key = framework.upper().strip()
        
        if framework_key in self.registry["frameworks"]:
            existing = self.registry["frameworks"][framework_key].get("keywords", [])
            # Merge and deduplicate keywords
            merged = list(set(existing + keywords))
            self.registry["frameworks"][framework_key]["keywords"] = merged
            self.registry["frameworks"][framework_key]["last_updated"] = datetime.now().isoformat()
            self._save_registry()
            return True
        return False
    
    def get_known_frameworks(self) -> List[str]:
        """Get all known framework names from registry."""
        return list(self.registry.get("frameworks", {}).keys())
    
    def get_framework_info(self, framework: str) -> Optional[Dict[str, Any]]:
        """Get full information about a framework."""
        framework_key = framework.upper().strip()
        return self.registry.get("frameworks", {}).get(framework_key)
    
    def get_framework_keywords(self, framework: str) -> List[str]:
        """Get keywords for routing to a specific framework."""
        info = self.get_framework_info(framework)
        if info:
            return info.get("keywords", [])
        return []
    
    def get_all_keywords_map(self) -> Dict[str, List[str]]:
        """Get a mapping of all frameworks to their keywords."""
        return {
            name: info.get("keywords", [])
            for name, info in self.registry.get("frameworks", {}).items()
            if info.get("keywords")
        }
    
    def is_learned(self, framework: str) -> bool:
        """Check if a framework has been learned already."""
        framework_key = framework.upper().strip()
        return framework_key in self.registry.get("frameworks", {})
    
    def get_source_url(self, framework: str) -> Optional[str]:
        """Get the source URL for a learned framework."""
        info = self.get_framework_info(framework)
        if info:
            return info.get("source_url")
        return None
    
    def unregister_compliance(self, framework: str) -> bool:
        """Remove a framework from the registry."""
        framework_key = framework.upper().strip()
        
        if framework_key in self.registry.get("frameworks", {}):
            del self.registry["frameworks"][framework_key]
            self._save_registry()
            logger.info(f"Unregistered compliance framework: {framework}")
            return True
        return False
    
    def get_frameworks_by_date(self, limit: int = 10) -> List[Dict[str, Any]]:
        """Get frameworks sorted by date learned (most recent first)."""
        frameworks = list(self.registry.get("frameworks", {}).values())
        frameworks.sort(
            key=lambda x: x.get("date_learned", ""), 
            reverse=True
        )
        return frameworks[:limit]
    
    def search_frameworks(self, query: str) -> List[str]:
        """Search frameworks by keywords or name."""
        query_lower = query.lower()
        matches = []
        
        for name, info in self.registry.get("frameworks", {}).items():
            # Check name
            if query_lower in name.lower():
                matches.append(name)
                continue
            
            # Check keywords
            keywords = info.get("keywords", [])
            if any(query_lower in kw.lower() for kw in keywords):
                matches.append(name)
                continue
            
            # Check description
            desc = info.get("description", "")
            if query_lower in desc.lower():
                matches.append(name)
        
        return matches
    
    def export_registry(self) -> Dict[str, Any]:
        """Export the full registry for backup/debugging."""
        return self.registry.copy()
    
    def import_registry(self, data: Dict[str, Any], merge: bool = True) -> bool:
        """Import registry data, optionally merging with existing."""
        try:
            if merge:
                for name, info in data.get("frameworks", {}).items():
                    if name not in self.registry["frameworks"]:
                        self.registry["frameworks"][name] = info
            else:
                self.registry = data
            
            self._save_registry()
            return True
        except Exception as e:
            logger.error(f"Failed to import registry: {e}")
            return False
