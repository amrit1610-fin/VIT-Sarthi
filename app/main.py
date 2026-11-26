# app/main.py
import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

# Database and Settings
from app.core.config import settings
from app.db.session import engine, Base
from app.db.models import Student, Phase1Baseline, Phase2Metrics, SemesterOutcome, CareerGuidance

# Phase Routers
from app.api.phase1_enrollment import router as phase1_router
from app.api.phase2_monitoring import router as phase2_router
from app.api.phase3_mlops import router as phase3_router
from app.api.phase4_guidance import router as phase4_router

# 1. Global Logging Configuration
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger("ai_student_system")

# 2. Application Lifespan (Startup / Shutdown Events)
@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Executes before the server starts taking requests.
    Automatically initializes the PostgreSQL database schemas if they don't exist.
    """
    logger.info("Initializing system dependencies...")
    try:
        # Create all tables stored in SQLAlchemy's metadata
        Base.metadata.create_all(bind=engine)
        logger.info("Database schemas verified/created successfully.")
    except Exception as e:
        logger.error(f"Failed to connect to the database or create schemas: {e}")
        # Depending on strictness, you might want to raise here to prevent boot without DB
    
    yield  # Server runs here
    
    logger.info("System shutting down. Cleaning up resources...")
    engine.dispose()

# 3. Initialize FastAPI Application
app = FastAPI(
    title=settings.PROJECT_NAME,
    description="An end-to-end, adaptive educational portal predicting academic risk and providing dynamic ML/NLP guidance.",
    version=settings.VERSION,
    lifespan=lifespan,
    docs_url="/docs",     
    redoc_url="/redoc"    
)

# 4. CORS Configuration for Frontend Integration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allows the VTOP page to talk to your local FastAPI server
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 5. Register Routers
app.include_router(phase1_router)
app.include_router(phase2_router)
app.include_router(phase3_router)
app.include_router(phase4_router)

# 6. Root Health Check
@app.get("/", tags=["Health"])
async def health_check():
    """Verifies the API is online and the MLOps pipeline is active."""
    return {
        "status": "online",
        "environment": settings.ENVIRONMENT,
        "system": settings.PROJECT_NAME,
        "phases_active": [1, 2, 3, 4]
    }