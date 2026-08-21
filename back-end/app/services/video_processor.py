import cv2
import hashlib
import os
import time
from pathlib import Path
from typing import List, Tuple, Optional
import numpy as np

from app.core.config import settings
from app.core.logger import logger
from app.schemas.forensic import (
    BoundingBox,
    FrameAnalysis,
    ForensicSummary,
    VideoMetadata,
    ForensicReportResponse
)
from app.services.face_detector import face_detector
from app.services.inference_engine import inference_engine
from app.services.grad_cam import grad_cam_service

class VideoProcessor:
    """
    End-to-end Video Forensics Processor:
    Metadata extraction, uniform temporal sampling, face tracking,
    batch neural inference, and risk metric aggregation.
    """
    def __init__(self, max_frames: int = settings.MAX_FRAMES_TO_SAMPLE):
        self.max_frames = max_frames

    def extract_metadata(self, video_path: Path) -> VideoMetadata:
        """Calculates video cryptographic hash, duration, resolution, and fps."""
        file_size_mb = os.path.getsize(video_path) / (1024 * 1024)

        # Compute SHA-256
        sha256 = hashlib.sha256()
        with open(video_path, 'rb') as f:
            for chunk in iter(lambda: f.read(65536), b''):
                sha256.update(chunk)
        file_hash = sha256.hexdigest()

        cap = cv2.VideoCapture(str(video_path))
        try:
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            duration_sec = total_frames / fps if fps > 0 else 0.0
            resolution = f"{width}x{height}"
        finally:
            cap.release()

        return VideoMetadata(
            filename=video_path.name,
            file_size_mb=round(file_size_mb, 2),
            total_frames=total_frames,
            fps=round(fps, 2),
            duration_sec=round(duration_sec, 2),
            resolution=resolution,
            sha256_hash=file_hash
        )

    def analyze_video(self, video_path: Path, report_id: str) -> ForensicReportResponse:
        """Executes complete forensic pipeline on the input video."""
        logger.info(f"Starting forensic analysis for video: {video_path.name} (Report ID: {report_id})")
        start_time = time.time()

        # 1. Metadata
        metadata = self.extract_metadata(video_path)

        cap = cv2.VideoCapture(str(video_path))
        frame_analyses: List[FrameAnalysis] = []
        scores: List[float] = []

        try:
            total_frames = max(1, metadata.total_frames)
            step = max(1, total_frames // self.max_frames)
            sample_indices = list(range(0, total_frames, step))[:self.max_frames]

            faces_batch = []
            frame_indices_with_faces = []
            bboxes = []

            # 2. Extract frames and detect faces
            for idx in sample_indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ret, frame_bgr = cap.read()
                if not ret or frame_bgr is None:
                    continue

                timestamp = round(idx / metadata.fps, 2) if metadata.fps > 0 else 0.0
                detected = face_detector.detect_and_crop(frame_bgr, target_size=settings.INPUT_SIZE)

                if detected:
                    face_rgb, (x, y, w, h) = detected[0]  # Analyze primary face
                    faces_batch.append(face_rgb)
                    frame_indices_with_faces.append((idx, timestamp, face_rgb))
                    bboxes.append(BoundingBox(x=x, y=y, w=w, h=h))
                else:
                    # Record frame where no face was detected
                    frame_analyses.append(FrameAnalysis(
                        frame_index=idx,
                        timestamp_sec=timestamp,
                        face_detected=False,
                        bbox=None,
                        prediction_score=0.5,
                        verdict="No Face",
                        confidence_pct=0.0,
                        face_crop_base64=None,
                        gradcam_base64=None
                    ))

            # 3. Batch Neural Inference
            if faces_batch:
                predictions = inference_engine.predict_batch(faces_batch)

                for i, (idx, timestamp, face_rgb) in enumerate(frame_indices_with_faces):
                    score = float(predictions[i][0])
                    scores.append(score)

                    is_fake = score <= settings.DEFAULT_CONFIDENCE_THRESHOLD
                    verdict = "Deepfake" if is_fake else "Real"
                    confidence = (1.0 - score) * 100.0 if is_fake else score * 100.0

                    # Generate Grad-CAM for faces
                    _, gradcam_base64 = grad_cam_service.generate_heatmap(face_rgb, score)
                    face_crop_base64 = grad_cam_service.image_to_base64(face_rgb)

                    frame_analyses.append(FrameAnalysis(
                        frame_index=idx,
                        timestamp_sec=timestamp,
                        face_detected=True,
                        bbox=bboxes[i],
                        prediction_score=round(score, 4),
                        verdict=verdict,
                        confidence_pct=round(confidence, 2),
                        face_crop_base64=face_crop_base64,
                        gradcam_base64=gradcam_base64
                    ))

        finally:
            cap.release()

        # Sort timeline by frame index
        frame_analyses.sort(key=lambda f: f.frame_index)

        # 4. Forensic Summary Aggregation (Peak & Ratio Manipulation Pooling)
        if scores:
            avg_score = float(np.mean(scores))
            fake_count = sum(1 for s in scores if s <= settings.DEFAULT_CONFIDENCE_THRESHOLD)
            real_count = len(scores) - fake_count
            fake_ratio = fake_count / max(1, len(scores))
            min_score = float(np.min(scores))

            # Forensic Rule: A video is Deepfake if >15% of frames contain synthetic artifacts
            # or if strong peak facial manipulation (score < 0.25) is detected.
            is_deepfake = (fake_ratio >= 0.15) or (avg_score <= settings.DEFAULT_CONFIDENCE_THRESHOLD) or (min_score < 0.25)
            
            if is_deepfake:
                overall_verdict = "Deepfake"
                # Robust confidence reflecting manipulation ratio and peak intensity
                overall_conf = max((1.0 - avg_score) * 100.0, fake_ratio * 100.0, (1.0 - min_score) * 95.0)
            else:
                overall_verdict = "Real"
                overall_conf = avg_score * 100.0

            # Find highest risk frame
            min_score_idx = int(np.argmin(scores))
            highest_risk_frame = frame_indices_with_faces[min_score_idx][0]
            highest_risk_score = round(float(scores[min_score_idx]), 4)

            # Determine Risk Level
            if overall_verdict == "Deepfake" and overall_conf >= 80.0:
                risk_level = "CRITICAL"
            elif overall_verdict == "Deepfake":
                risk_level = "HIGH"
            elif overall_conf < 70.0:
                risk_level = "MODERATE"
            else:
                risk_level = "LOW"
        else:
            avg_score = 0.5
            fake_count = 0
            real_count = 0
            overall_verdict = "Inconclusive (No Faces)"
            overall_conf = 0.0
            highest_risk_frame = None
            highest_risk_score = None
            risk_level = "MODERATE"

        summary = ForensicSummary(
            overall_verdict=overall_verdict,
            overall_confidence_pct=round(overall_conf, 2),
            average_prediction_score=round(avg_score, 4),
            total_sampled_frames=len(frame_analyses),
            faces_detected_count=len(scores),
            fake_frames_count=fake_count,
            real_frames_count=real_count,
            highest_risk_frame_index=highest_risk_frame,
            highest_risk_score=highest_risk_score,
            risk_level=risk_level
        )

        elapsed = time.time() - start_time
        logger.info(f"Completed analysis in {elapsed:.2f}s: Verdict={overall_verdict} ({overall_conf:.2f}%)")

        return ForensicReportResponse(
            report_id=report_id,
            timestamp=time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
            video_metadata=metadata,
            summary=summary,
            timeline=frame_analyses,
            pdf_report_url=f"/api/v1/report/{report_id}"
        )

video_processor = VideoProcessor()
