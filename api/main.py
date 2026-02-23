"""
FastAPI Main Application
Compliance Audit API - Entry Point
"""
import logging
import sys
from pathlib import Path
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from .config import settings
from .routes import health, frameworks, audit, reports
from .websocket import router as websocket_router

# Configure logging
logging.basicConfig(
    level=getattr(logging, settings.LOG_LEVEL),
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Application lifespan handler.
    Runs on startup and shutdown.
    """
    # Startup
    logger.info(f"Starting {settings.APP_NAME} v{settings.APP_VERSION}")
    logger.info(f"Output directory: {settings.OUTPUT_DIR}")
    
    # Ensure directories exist
    settings.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    yield
    
    # Shutdown
    logger.info("Shutting down...")


# Create FastAPI app
app = FastAPI(
    title=settings.APP_NAME,
    description="""
    ## Compliance Audit API
    
    A comprehensive multi-agent system for compliance auditing across regulatory frameworks.
    
    ### Supported Frameworks
    - **HIPAA** - Healthcare privacy and security
    - **GDPR** - EU data protection
    - **OSHA** - Workplace safety
    - **PCI-DSS** - Payment card security
    - **Airworthiness** - Aviation maintenance (FAA/EASA/DGCA)
    - **ISO** - Quality management standards
    - **NIST** - Cybersecurity framework
    
    ### Features
    - Multi-file upload and parallel processing
    - Automatic framework detection
    - VLM-powered image analysis for defects
    - Detailed violation reporting with remediation
    - Combined and per-file PDF reports
    - Annotated PDFs with violation highlighting
    """,
    version=settings.APP_VERSION,
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify allowed origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Exception handlers
@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    logger.error(f"Unhandled exception: {exc}")
    return JSONResponse(
        status_code=500,
        content={
            "error": "Internal server error",
            "detail": str(exc) if settings.DEBUG else "An unexpected error occurred"
        }
    )


# Include routers
app.include_router(health.router)
app.include_router(frameworks.router)
app.include_router(audit.router)
app.include_router(reports.router)
app.include_router(websocket_router)


# For running directly
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "api.main:app",
        host=settings.HOST,
        port=settings.PORT,
        reload=settings.DEBUG,
        workers=settings.WORKERS
    )
