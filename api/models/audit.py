"""
Audit Data Models - Internal representations for audit processing.
"""
from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
from datetime import datetime
from enum import Enum
from dataclasses import dataclass, field
import uuid


class AuditState(str, Enum):
    """Internal audit processing states."""
    PENDING = "pending"
    PARSING = "parsing"
    ROUTING = "routing"
    ANALYZING = "analyzing"
    VALIDATING = "validating"
    GENERATING_REPORTS = "generating_reports"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class AuditFile:
    """Represents a single file in the audit."""
    filename: str
    file_bytes: bytes
    content_type: str
    parsed_content: Optional[Dict[str, Any]] = None
    frameworks_detected: List[str] = field(default_factory=list)
    reports: List[Dict[str, Any]] = field(default_factory=list)
    images: List[Any] = field(default_factory=list)
    processed: bool = False
    error: Optional[str] = None


@dataclass 
class AuditJob:
    """Represents a complete audit job."""
    audit_id: str
    state: AuditState
    created_at: datetime
    updated_at: datetime
    
    # Configuration
    frameworks_requested: List[str]
    include_images: bool
    generate_per_file_reports: bool
    api_key: str
    
    # Files
    files: List[AuditFile] = field(default_factory=list)
    
    # Progress
    progress: int = 0
    current_step: str = ""
    
    # Results
    all_reports: List[Dict[str, Any]] = field(default_factory=list)
    judgment: Optional[Dict[str, Any]] = None
    
    # Report paths
    combined_report_path: Optional[str] = None
    per_file_report_paths: List[str] = field(default_factory=list)
    annotated_pdf_paths: List[str] = field(default_factory=list)
    
    # Errors
    errors: List[str] = field(default_factory=list)
    
    completed_at: Optional[datetime] = None
    
    @classmethod
    def create(
        cls,
        frameworks: List[str],
        include_images: bool,
        generate_per_file_reports: bool,
        api_key: str
    ) -> "AuditJob":
        """Create a new audit job."""
        now = datetime.utcnow()
        audit_id = f"audit_{now.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"
        
        return cls(
            audit_id=audit_id,
            state=AuditState.PENDING,
            created_at=now,
            updated_at=now,
            frameworks_requested=frameworks,
            include_images=include_images,
            generate_per_file_reports=generate_per_file_reports,
            api_key=api_key
        )
    
    def update_state(self, state: AuditState, step: str = "", progress: int = None):
        """Update audit state."""
        self.state = state
        self.current_step = step
        self.updated_at = datetime.utcnow()
        if progress is not None:
            self.progress = progress
        
        if state == AuditState.COMPLETED or state == AuditState.FAILED:
            self.completed_at = datetime.utcnow()
    
    def add_error(self, error: str):
        """Add an error to the audit."""
        self.errors.append(error)
        self.updated_at = datetime.utcnow()


# In-memory audit store (replace with database for production)
class AuditStore:
    """Simple in-memory store for audit jobs."""
    
    def __init__(self):
        self._audits: Dict[str, AuditJob] = {}
    
    def save(self, audit: AuditJob) -> None:
        """Save or update an audit job."""
        self._audits[audit.audit_id] = audit
    
    def get(self, audit_id: str) -> Optional[AuditJob]:
        """Get an audit job by ID."""
        return self._audits.get(audit_id)
    
    def list_recent(self, limit: int = 10) -> List[AuditJob]:
        """List recent audit jobs."""
        audits = sorted(
            self._audits.values(),
            key=lambda a: a.created_at,
            reverse=True
        )
        return audits[:limit]
    
    def delete(self, audit_id: str) -> bool:
        """Delete an audit job."""
        if audit_id in self._audits:
            del self._audits[audit_id]
            return True
        return False


# Global audit store instance
audit_store = AuditStore()
