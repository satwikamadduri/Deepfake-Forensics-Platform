import os
from pathlib import Path
from dataclasses import dataclass

@dataclass
class Settings:
    PROJECT_NAME: str = "Deepfake Forensics & Video Authenticity Platform"
    API_V1_STR: str = "/api/v1"
    VERSION: str = "2.0.0"

    # Base paths
    BASE_DIR: Path = Path(__file__).resolve().parent.parent.parent
    MODELS_DIR: Path = BASE_DIR / "my_model_mini"
    ONNX_MODEL_PATH: Path = MODELS_DIR / "model.onnx"
    UPLOADS_DIR: Path = BASE_DIR / "uploads"
    REPORTS_DIR: Path = BASE_DIR / "reports"
    STATIC_DIR: Path = BASE_DIR / "static"

    # Inference settings
    INPUT_SIZE: tuple[int, int] = (128, 128)
    MAX_FRAMES_TO_SAMPLE: int = 30
    DEFAULT_CONFIDENCE_THRESHOLD: float = 0.50
    USE_ONNX: bool = True

settings = Settings()

# Ensure runtime directories exist
settings.UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
settings.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
