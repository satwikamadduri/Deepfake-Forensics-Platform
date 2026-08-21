import pytest
import numpy as np
from app.services.inference_engine import inference_engine
from app.services.face_detector import face_detector
from app.services.grad_cam import grad_cam_service

def test_inference_engine_prediction_shape():
    dummy_rgb = np.random.randint(0, 255, (128, 128, 3), dtype=np.uint8)
    pred = inference_engine.predict_single(dummy_rgb)
    assert isinstance(pred, float)
    assert 0.0 <= pred <= 1.0

def test_inference_engine_batch():
    batch = [np.random.rand(128, 128, 3).astype(np.float32) for _ in range(3)]
    preds = inference_engine.predict_batch(batch)
    assert len(preds) == 3
    for p in preds:
        assert 0.0 <= float(p[0]) <= 1.0

def test_grad_cam_generation():
    dummy_face = np.random.randint(0, 255, (128, 128, 3), dtype=np.uint8)
    overlay, uri = grad_cam_service.generate_heatmap(dummy_face, prediction_score=0.2)
    assert overlay.shape == (128, 128, 3)
    assert uri.startswith("data:image/jpeg;base64,")

def test_face_detector_empty():
    assert face_detector.detect_and_crop(None) == []
    empty_frame = np.zeros((0, 0, 3), dtype=np.uint8)
    assert face_detector.detect_and_crop(empty_frame) == []
