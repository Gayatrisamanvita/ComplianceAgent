"""
FastAPI Configuration Settings
"""
from pydantic_settings import BaseSettings
from pathlib import Path
from typing import Optional
import os


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""
    
    # API Settings
    APP_NAME: str = "Compliance Audit API"
    APP_VERSION: str = "1.0.0"
    DEBUG: bool = False
    
    # API Keys
    NVIDIA_API_KEY: str = ""
    GEMINI_API_KEY: Optional[str] = None
    API_KEY: Optional[str] = None  # For API authentication
    
    # LLM Settings
    LLM_PROVIDER: str = "nvidia"
    
    # External Services
    EXTERNAL_JUDGE_URL: Optional[str] = "http://localhost:8000/api/v1/evaluate/agent"
    
    # Paths
    BASE_DIR: Path = Path(__file__).parent.parent
    OUTPUT_DIR: Path = BASE_DIR / "output"
    MODELS_DIR: Path = BASE_DIR / "models"
    KNOWLEDGE_DIR: Path = BASE_DIR / "knowledge"
    CHROMA_DB_DIR: Path = BASE_DIR / "chroma_db"
    
    # Server Settings
    HOST: str = "0.0.0.0"
    PORT: int = 8080
    WORKERS: int = 1
    
    # Logging
    LOG_LEVEL: str = "INFO"
    
    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        extra = "ignore"
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # Ensure directories exist
        self.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# Global settings instance
settings = Settings()


# Available compliance frameworks
AVAILABLE_FRAMEWORKS = [
    {"id": "HIPAA", "name": "HIPAA", "description": "Healthcare privacy and security"},
    {"id": "GDPR", "name": "GDPR", "description": "EU data protection regulation"},
    {"id": "OSHA", "name": "OSHA", "description": "Workplace safety standards"},
    {"id": "PCI-DSS", "name": "PCI-DSS", "description": "Payment card security"},
    {"id": "AIRWORTHINESS", "name": "Airworthiness", "description": "Aviation maintenance (FAA/EASA/DGCA)"},
    {"id": "NIST", "name": "NIST", "description": "Cybersecurity framework"},
    {"id": "ISO", "name": "ISO", "description": "Quality management standards"},
    {"id": "ISO 9001", "name": "ISO 9001", "description": "Quality management systems"},
    {"id": "ISO 14001", "name": "ISO 14001", "description": "Environmental management"},
    {"id": "ISO 27001", "name": "ISO 27001", "description": "Information security"},
    {"id": "SOC 2", "name": "SOC 2", "description": "Service organization controls"},
    {"id": "auto", "name": "Auto-Detect", "description": "Automatically detect applicable frameworks"},
]
