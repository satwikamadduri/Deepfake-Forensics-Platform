from typing import List, Optional
from pydantic import BaseModel, Field

class BoundingBox(BaseModel):
    x: int
    y: int
    w: int
    h: int

class FrameAnalysis(BaseModel):
    frame_index: int
    timestamp_sec: float
    face_detected: bool
    bbox: Optional[BoundingBox] = None
    prediction_score: float = Field(..., description="Raw model sigmoid probability (0=Deepfake, 1=Real)")
    verdict: str = Field(..., description="'Deepfake' or 'Real'")
    confidence_pct: float
    face_crop_base64: Optional[str] = None
    gradcam_base64: Optional[str] = None

class VideoMetadata(BaseModel):
    filename: str
    file_size_mb: float
    total_frames: int
    fps: float
    duration_sec: float
    resolution: str
    sha256_hash: str

class ForensicSummary(BaseModel):
    overall_verdict: str
    overall_confidence_pct: float
    average_prediction_score: float
    total_sampled_frames: int
    faces_detected_count: int
    fake_frames_count: int
    real_frames_count: int
    highest_risk_frame_index: Optional[int] = None
    highest_risk_score: Optional[float] = None
    risk_level: str = Field(..., description="'CRITICAL', 'HIGH', 'MODERATE', 'LOW'")

class ForensicReportResponse(BaseModel):
    report_id: str
    timestamp: str
    video_metadata: VideoMetadata
    summary: ForensicSummary
    timeline: List[FrameAnalysis]
    pdf_report_url: Optional[str] = None
