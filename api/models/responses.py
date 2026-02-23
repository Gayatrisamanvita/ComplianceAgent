"""
Pydantic Response Models for API endpoints.
"""
from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
from datetime import datetime
from enum import Enum


class AuditStatus(str, Enum):
    """Audit processing status."""
    QUEUED = "queued"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


class SeverityLevel(str, Enum):
    """Violation severity levels."""
    CRITICAL = "CRITICAL"
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"


class FrameworkInfo(BaseModel):
    """Framework information."""
    id: str
    name: str
    description: str


class ViolationResponse(BaseModel):
    """Single violation details."""
    id: str
    severity: SeverityLevel
    framework: str
    section: str
    title: str
    description: str
    evidence: str
    remedy: str
    page_num: Optional[int] = None
    location: Optional[str] = None


class ViolationCounts(BaseModel):
    """Violation count summary."""
    critical: int = 0
    high: int = 0
    medium: int = 0
    low: int = 0
    total: int = 0


class FrameworkResult(BaseModel):
    """Result for a single framework."""
    framework: str
    score: float
    status: str
    violations: List[ViolationResponse]
    recommendations: List[str]


class FileResult(BaseModel):
    """Result for a single processed file."""
    filename: str
    frameworks_detected: List[str]
    violations_count: int
    score: float
    status: str


class ReportPaths(BaseModel):
    """Paths to generated report files."""
    combined_report: Optional[str] = None
    per_file_reports: List[str] = []
    annotated_pdfs: List[str] = []


class JudgmentResult(BaseModel):
    """Final judgment from judge agent."""
    final_score: float
    final_status: str
    approved: bool
    validation_notes: str
    recommendations: List[str]
    cross_framework_issues: List[str]
    framework_scores: Dict[str, float]
    total_violations: ViolationCounts


class AuditStartResponse(BaseModel):
    """Response when starting a new audit."""
    audit_id: str
    status: AuditStatus
    message: str
    created_at: datetime
    
    class Config:
        json_schema_extra = {
            "example": {
                "audit_id": "audit_20260118_180530",
                "status": "queued",
                "message": "Audit started successfully",
                "created_at": "2026-01-18T18:05:30Z"
            }
        }


class AuditStatusResponse(BaseModel):
    """Response for audit status check."""
    audit_id: str
    status: AuditStatus
    progress: int = Field(ge=0, le=100)
    message: str
    status_message: Optional[str] = None  # For frontend status display
    files_count: int
    files_processed: List[FileResult] = []
    current_step: Optional[str] = None
    errors: List[str] = []


class AuditResultResponse(BaseModel):
    """Complete audit result response."""
    audit_id: str
    status: AuditStatus
    created_at: datetime
    completed_at: Optional[datetime] = None
    
    # Summary
    files_count: int
    frameworks_checked: List[str]
    
    # Results
    files_processed: List[FileResult]
    judgment: Optional[Dict[str, Any]] = None  # Changed to Dict for flexibility
    framework_results: List[FrameworkResult] = []
    all_reports: List[Dict[str, Any]] = []  # Raw reports for violations table
    
    # Reports
    reports: Optional[ReportPaths] = None
    reports_info: Optional[Dict[str, Any]] = None  # Filenames for download buttons
    
    # Errors
    errors: List[str] = []


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    version: str
    timestamp: datetime
    components: Dict[str, str]


class ErrorResponse(BaseModel):
    """Error response."""
    error: str
    detail: Optional[str] = None
    status_code: int
