"""
Configuration management for the Compliance Audit Agent.
"""
import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Base paths
BASE_DIR = Path(__file__).parent
KNOWLEDGE_DIR = BASE_DIR / "knowledge"
OUTPUT_DIR = BASE_DIR / "output"
SAMPLE_DATA_DIR = BASE_DIR / "sample_data"

# Ensure directories exist
OUTPUT_DIR.mkdir(exist_ok=True)
KNOWLEDGE_DIR.mkdir(exist_ok=True)

# NVIDIA API Configuration
NVIDIA_API_KEY = os.getenv("NVIDIA_API_KEY", "")
MODEL_NAME = os.getenv("MODEL_NAME", "meta/llama-3.1-70b-instruct")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "nvidia/nv-embedqa-e5-v5")

# Gemini API Configuration (for VLM - Vision Language Model)
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-1.5-flash-latest")  # Use -latest suffix for current version

# LLM Settings
LLM_CONFIG = {
    "temperature": 0.3,
    "top_p": 0.7,
    "max_tokens": 4096,
}

# Provider Selection (for Phase 1 abstraction layer)
# Options: nvidia, databricks, groq, openai
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "nvidia")

# Options: chromadb, databricks
VECTOR_STORE = os.getenv("VECTOR_STORE", "chromadb")

# Options: gemini, openai
VLM_PROVIDER = os.getenv("VLM_PROVIDER", "gemini")

# Databricks Configuration (for Databricks migration)
DATABRICKS_HOST = os.getenv("DATABRICKS_HOST", "")
DATABRICKS_TOKEN = os.getenv("DATABRICKS_TOKEN", "")
DATABRICKS_ENDPOINT = os.getenv("DATABRICKS_ENDPOINT", "")

# Groq Configuration
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")

# OpenAI Configuration
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")

# External LLM-as-Judge Configuration
# The webapp should be started separately: cd webapp/backend && uvicorn judge_meta_framework.api.main:app --port 8000
# Use the /agent endpoint which is designed for agent integrations and handles PDF generation
EXTERNAL_JUDGE_URL = os.getenv("EXTERNAL_JUDGE_URL", "http://localhost:8000/api/v1/evaluate/agent")
EXTERNAL_JUDGE_API_KEY = os.getenv("EXTERNAL_JUDGE_API_KEY", "test1234")
EXTERNAL_JUDGE_TIMEOUT = int(os.getenv("EXTERNAL_JUDGE_TIMEOUT", "3600"))
USE_EXTERNAL_JUDGE = os.getenv("USE_EXTERNAL_JUDGE", "true").lower() == "true"

# Compliance Types
COMPLIANCE_TYPES = [
    "HIPAA",
    "GDPR", 
    "OSHA",
    "PCI-DSS",
    "ISO",
    "NIST",
    "AIRWORTHINESS"
]

# Routing Keywords
COMPLIANCE_KEYWORDS = {
    "HIPAA": [
        "hipaa", "phi", "protected health information", "patient", "medical record",
        "healthcare", "health insurance", "covered entity", "business associate",
        "ePHI", "medical", "diagnosis", "treatment", "prescription", "hospital",
        "doctor", "nurse", "clinic", "health plan", "clearinghouse"
    ],
    "GDPR": [
        "gdpr", "personal data", "data subject", "consent", "eu citizen",
        "european union", "data protection", "dpa", "right to erasure",
        "data controller", "data processor", "lawful basis", "privacy policy",
        "cookie", "data breach notification", "dpo", "data protection officer"
    ],
    "OSHA": [
        "osha", "occupational safety", "workplace safety", "hazard", "injury",
        "ppe", "personal protective equipment", "safety training", "msds",
        "material safety", "chemical exposure", "ergonomic", "accident report",
        "safety violation", "osha 300", "recordkeeping", "workplace hazard"
    ],
    "PCI-DSS": [
        "pci", "pci-dss", "payment card", "credit card", "cardholder",
        "pan", "primary account number", "cvv", "cvc", "card verification",
        "merchant", "payment processor", "tokenization", "encryption",
        "card data", "transaction", "payment security"
    ],
    "ISO": [
        "iso", "iso 27001", "iso 27002", "iso 9001", "information security",
        "quality management", "isms", "certification", "audit trail",
        "control objective", "risk assessment", "security policy",
        "asset management", "access control policy"
    ],
    "NIST": [
        "nist", "cybersecurity framework", "csf", "security controls",
        "risk management", "identify", "protect", "detect", "respond", "recover",
        "nist 800", "sp 800", "federal", "fips", "security assessment"
    ],
    "AIRWORTHINESS": [
        "airworthiness", "airworthiness directive", "ad", "faa", "dgca", "easa", "caa",
        "aircraft", "aviation", "flight safety", "aircraft maintenance", "mro",
        "type certificate", "supplemental type certificate", "stc", "aircraft inspection",
        "mandatory inspection", "service bulletin", "sb", "maintenance program",
        "aircraft component", "airframe", "engine overhaul", "propeller",
        "landing gear", "wing", "fuselage", "avionics", "flight control",
        "corrosion", "fatigue crack", "structural damage", "aircraft repair",
        "civil aviation", "airline", "flight operations", "certificate of airworthiness",
        "continuing airworthiness", "aircraft registration", "pilot", "flight crew"
    ]
}

# Report Styling
COLORS = {
    "critical": "#EF4444",  # Red
    "high": "#F97316",      # Orange
    "medium": "#EAB308",    # Yellow
    "low": "#22C55E",       # Green
    "info": "#3B82F6",      # Blue
    "pass": "#22C55E",      # Green
    "fail": "#EF4444",      # Red
    "warning": "#F97316",   # Orange
    "header": "#1E40AF",    # Dark Blue
    "background": "#F8FAFC", # Light Gray
    "text": "#1E293B",      # Dark Gray
}

# Severity Levels
SEVERITY_LEVELS = {
    "CRITICAL": {"score": 1, "color": COLORS["critical"]},
    "HIGH": {"score": 2, "color": COLORS["high"]},
    "MEDIUM": {"score": 3, "color": COLORS["medium"]},
    "LOW": {"score": 4, "color": COLORS["low"]},
}

# ChromaDB Settings
CHROMA_PERSIST_DIR = BASE_DIR / "chroma_db"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

# Compliance Registry Settings
REGISTRY_COLLECTION_NAME = "compliance_registry"

# Web Scraping Settings
WEB_SCRAPE_TIMEOUT = 30  # seconds
MAX_SCRAPE_PAGES = 3  # Maximum pages to scrape per compliance
WEB_SCRAPE_USER_AGENT = "Mozilla/5.0 (compatible; ComplianceAuditBot/1.0)"

# Dynamic Learning Settings
AUTO_LEARN_COMPLIANCE = True  # Automatically learn new compliances from web
MAX_RULES_CONTENT_LENGTH = 50000  # Maximum characters to store for scraped rules

# Grounded SAM Settings
USE_GROUNDED_SAM = True  # Use Grounded SAM for defect detection (vs VLM+SAM)
DEFECT_DETECTION_PROMPT = "crack . corrosion . rust . damage . dent . scratch . wear . deterioration"
GROUNDED_SAM_BOX_THRESHOLD = 0.25  # Confidence threshold for box detection
GROUNDED_SAM_TEXT_THRESHOLD = 0.25  # Confidence threshold for text matching


