import os
import uuid
import shutil
from pathlib import Path
from typing import Dict
from fastapi import APIRouter, UploadFile, File, HTTPException, BackgroundTasks
from fastapi.responses import FileResponse, JSONResponse

from app.core.config import settings
from app.core.logger import logger
from app.schemas.forensic import ForensicReportResponse
from app.services.video_processor import video_processor
from app.services.report_service import report_service
from app.services.inference_engine import inference_engine

router = APIRouter()

# In-memory store for recent forensic reports
REPORTS_CACHE: Dict[str, ForensicReportResponse] = {}

@router.get("/health", tags=["System"])
async def health_check():
    """Returns system status, active inference backend, and model metadata."""
    return {
        "status": "online",
        "service": settings.PROJECT_NAME,
        "version": settings.VERSION,
        "inference_engine": inference_engine.mode,
        "onnx_available": settings.ONNX_MODEL_PATH.exists(),
        "input_resolution": f"{settings.INPUT_SIZE[0]}x{settings.INPUT_SIZE[1]}"
    }

@router.post("/detect", response_model=ForensicReportResponse, tags=["Forensics"])
async def analyze_video(
    file: UploadFile = File(...),
    background_tasks: BackgroundTasks = BackgroundTasks()
):
    """
    Accepts an uploaded video (.mp4, .avi, .mov, .mkv), runs full facial
    forensic verification, and returns frame-by-frame telemetry with Grad-CAM explainability.
    """
    allowed_extensions = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
    file_ext = Path(file.filename).suffix.lower()

    if file_ext not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file format '{file_ext}'. Allowed formats: {', '.join(allowed_extensions)}"
        )

    report_id = str(uuid.uuid4())[:8]
    temp_filename = f"{report_id}_{file.filename}"
    temp_video_path = settings.UPLOADS_DIR / temp_filename

    # Save uploaded file
    try:
        with open(temp_video_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
    except Exception as e:
        logger.error(f"Failed to save upload: {e}")
        raise HTTPException(status_code=500, detail="Failed to write uploaded file to disk.")

    try:
        # Run forensic analysis
        report_data = video_processor.analyze_video(temp_video_path, report_id)

        # Pre-generate PDF report in background
        report_service.generate_pdf(report_data)

        # Cache report in memory
        REPORTS_CACHE[report_id] = report_data

        return report_data

    except Exception as e:
        logger.error(f"Forensic analysis failed for {file.filename}: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Analysis pipeline error: {str(e)}")

    finally:
        # Clean up temporary uploaded video
        if temp_video_path.exists():
            try:
                os.remove(temp_video_path)
            except Exception as e:
                logger.debug(f"Temporary file cleanup notice: {e}")

@router.get("/report/{report_id}", tags=["Forensics"])
async def download_report_pdf(report_id: str):
    """Downloads the tamper-evident PDF Forensic Audit Report for a given analysis."""
    pdf_path = settings.REPORTS_DIR / f"forensic_report_{report_id}.pdf"

    # If not yet on disk but in cache, generate it
    if not pdf_path.exists() and report_id in REPORTS_CACHE:
        pdf_path = report_service.generate_pdf(REPORTS_CACHE[report_id])

    if not pdf_path.exists():
        raise HTTPException(status_code=404, detail="Forensic report not found or expired.")

    return FileResponse(
        path=pdf_path,
        media_type="application/pdf",
        filename=f"Deepfake_Forensic_Report_{report_id}.pdf"
    )
