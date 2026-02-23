"""
Pydantic Request Models for API endpoints.
"""
from pydantic import BaseModel, Field
from typing import List, Optional
from enum import Enum


class ContentType(str, Enum):
    """Supported content types for audit."""
    TEXT = "text"
    PDF = "pdf"
    DOCX = "docx"
    IMAGE = "image"
    URL = "url"


class AuditRequest(BaseModel):
    """Request body for starting an audit (used with file upload)."""
    frameworks: List[str] = Field(
        default=["auto"],
        description="Frameworks to check. Use 'auto' for automatic detection."
    )
    include_images: bool = Field(
        default=True,
        description="Whether to analyze images using VLM"
    )
    generate_per_file_reports: bool = Field(
        default=True,
        description="Generate individual PDF reports for each file"
    )
    
    class Config:
        json_schema_extra = {
            "example": {
                "frameworks": ["auto"],
                "include_images": True,
                "generate_per_file_reports": True
            }
        }


class TextAuditRequest(BaseModel):
    """Request for auditing text content directly."""
    content: str = Field(..., description="Text content to audit")
    frameworks: List[str] = Field(
        default=["auto"],
        description="Frameworks to check"
    )
    
    class Config:
        json_schema_extra = {
            "example": {
                "content": "Patient medical records are stored on unencrypted drives...",
                "frameworks": ["HIPAA"]
            }
        }


class UrlAuditRequest(BaseModel):
    """Request for auditing content from a URL."""
    url: str = Field(..., description="URL to fetch and audit")
    frameworks: List[str] = Field(
        default=["auto"],
        description="Frameworks to check"
    )
