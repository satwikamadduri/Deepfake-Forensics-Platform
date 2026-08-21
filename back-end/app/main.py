import os
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

from app.core.config import settings
from app.core.logger import logger
from app.api.routes import router as api_router

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info(f"=== {settings.PROJECT_NAME} v{settings.VERSION} Started ===")
    logger.info(f"Interactive UI Dashboard: http://localhost:8000")
    logger.info(f"OpenAPI Documentation: http://localhost:8000/docs")
    yield
    logger.info("Deepfake Forensics Engine Shutdown Cleanly.")

app = FastAPI(
    title=settings.PROJECT_NAME,
    version=settings.VERSION,
    description="Enterprise Deepfake Video Forensics & Authenticity Verification API with Explainable AI (Grad-CAM) & ONNX Runtime Optimization.",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan
)

# CORS Configuration for local & cloud clients
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register API Router
app.include_router(api_router, prefix=settings.API_V1_STR)

# Mount static files for frontend dashboard
if settings.STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(settings.STATIC_DIR)), name="static")

@app.get("/", include_in_schema=False)
async def serve_dashboard():
    """Serves the main interactive Forensics Dashboard."""
    index_file = settings.STATIC_DIR / "index.html"
    if index_file.exists():
        return FileResponse(index_file)
    return {"message": f"Welcome to {settings.PROJECT_NAME}. View docs at /docs"}
