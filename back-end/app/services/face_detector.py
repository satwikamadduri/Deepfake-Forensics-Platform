import cv2
import numpy as np
from typing import List, Tuple, Optional
from app.core.logger import logger

class FaceDetector:
    """
    High-precision face detection engine using MediaPipe Face Detection
    with automatic fallback to OpenCV Haar Cascades.
    """
    def __init__(self, min_detection_confidence: float = 0.5):
        self.min_confidence = min_detection_confidence
        self.mp_face_detection = None
        self.detector = None
        self.haar_cascade = None

        # Attempt to initialize MediaPipe Face Detection
        try:
            import mediapipe as mp
            if hasattr(mp, 'solutions') and hasattr(mp.solutions, 'face_detection'):
                self.mp_face_detection = mp.solutions.face_detection
                self.detector = self.mp_face_detection.FaceDetection(
                    model_selection=1,  # 0 for short-range (<2m), 1 for full-range (up to 5m)
                    min_detection_confidence=min_detection_confidence
                )
                logger.info("Initialized Google MediaPipe Face Detection engine.")
        except Exception as e:
            logger.warning(f"MediaPipe initialization failed: {e}. Falling back to Haar Cascade.")

        # Always prepare Haar cascade as reliable fallback
        try:
            cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
            self.haar_cascade = cv2.CascadeClassifier(cascade_path)
            logger.info("Initialized OpenCV Haar Cascade fallback detector.")
        except Exception as e:
            logger.error(f"Failed to load Haar cascade: {e}")

    def detect_and_crop(self, frame_bgr: np.ndarray, target_size: Tuple[int, int] = (128, 128)) -> List[Tuple[np.ndarray, Tuple[int, int, int, int]]]:
        """
        Detects faces in frame_bgr, crops them, converts to RGB, and resizes to target_size.
        Returns list of tuples: (resized_face_rgb, (x, y, w, h))
        """
        if frame_bgr is None or frame_bgr.size == 0:
            return []

        h, w, _ = frame_bgr.shape
        cropped_results = []

        # 1. Try MediaPipe
        if self.detector is not None:
            try:
                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                results = self.detector.process(frame_rgb)
                if results.detections:
                    for detection in results.detections:
                        bbox = detection.location_data.relative_bounding_box
                        x = max(0, int(bbox.xmin * w))
                        y = max(0, int(bbox.ymin * h))
                        bw = min(w - x, int(bbox.width * w))
                        bh = min(h - y, int(bbox.height * h))

                        # Expand margin slightly for facial perimeter
                        margin_x = int(bw * 0.1)
                        margin_y = int(bh * 0.1)
                        x1 = max(0, x - margin_x)
                        y1 = max(0, y - margin_y)
                        x2 = min(w, x + bw + margin_x)
                        y2 = min(h, y + bh + margin_y)

                        face_crop = frame_rgb[y1:y2, x1:x2]
                        if face_crop.shape[0] > 0 and face_crop.shape[1] > 0:
                            resized = cv2.resize(face_crop, target_size, interpolation=cv2.INTER_AREA)
                            cropped_results.append((resized, (x1, y1, x2 - x1, y2 - y1)))
                    if cropped_results:
                        return cropped_results
            except Exception as e:
                logger.debug(f"MediaPipe detection error: {e}, falling back to Haar.")

        # 2. Fallback: Haar Cascade
        if self.haar_cascade is not None:
            gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
            faces = self.haar_cascade.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(30, 30)
            )
            for (x, y, bw, bh) in faces:
                face_crop_bgr = frame_bgr[y:y+bh, x:x+bw]
                if face_crop_bgr.shape[0] > 0 and face_crop_bgr.shape[1] > 0:
                    face_crop_rgb = cv2.cvtColor(face_crop_bgr, cv2.COLOR_BGR2RGB)
                    resized = cv2.resize(face_crop_rgb, target_size, interpolation=cv2.INTER_AREA)
                    cropped_results.append((resized, (int(x), int(y), int(bw), int(bh))))

        return cropped_results

# Singleton instance
face_detector = FaceDetector()
