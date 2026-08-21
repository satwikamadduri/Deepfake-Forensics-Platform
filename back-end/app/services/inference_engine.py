import numpy as np
from pathlib import Path
from typing import List, Union
from app.core.config import settings
from app.core.logger import logger

class InferenceEngine:
    """
    Unified Inference Engine supporting ONNX Runtime (High performance CPU/GPU)
    and TensorFlow SavedModel fallback.
    """
    def __init__(self, onnx_model_path: Path = settings.ONNX_MODEL_PATH, tf_model_dir: Path = settings.MODELS_DIR):
        self.onnx_session = None
        self.tf_model_fn = None
        self.mode = "none"

        # 1. Attempt loading ONNX Runtime
        if settings.USE_ONNX and onnx_model_path.exists():
            try:
                import onnxruntime as ort
                # Set thread count and optimization level
                sess_options = ort.SessionOptions()
                sess_options.intra_op_num_threads = 4
                sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                
                self.onnx_session = ort.InferenceSession(
                    str(onnx_model_path),
                    sess_options=sess_options,
                    providers=['CPUExecutionProvider']
                )
                self.input_name = self.onnx_session.get_inputs()[0].name
                self.output_name = self.onnx_session.get_outputs()[0].name
                self.mode = "onnx"
                logger.info(f"Initialized ONNX Runtime inference engine ({onnx_model_path.name}).")
                return
            except Exception as e:
                logger.warning(f"Failed to load ONNX session: {e}. Falling back to TensorFlow.")

        # 2. Fallback: TensorFlow SavedModel
        try:
            import tensorflow as tf
            tf_model = tf.saved_model.load(str(tf_model_dir))
            self.tf_model_fn = tf_model.signatures["serving_default"]
            self.mode = "tensorflow"
            logger.info("Initialized TensorFlow SavedModel inference engine.")
        except Exception as e:
            logger.error(f"Failed to load TensorFlow model: {e}")
            raise RuntimeError(f"No inference model could be loaded from {onnx_model_path} or {tf_model_dir}")

    def predict_batch(self, frames_rgb: Union[np.ndarray, List[np.ndarray]]) -> np.ndarray:
        """
        Runs batch prediction on RGB normalized frames [0.0 - 1.0].
        Returns numpy array of shape (N, 1) containing sigmoid predictions (0=Deepfake, 1=Real).
        """
        if isinstance(frames_rgb, list):
            frames_rgb = np.array(frames_rgb, dtype=np.float32)

        if frames_rgb.ndim == 3:
            frames_rgb = np.expand_dims(frames_rgb, axis=0)

        # Normalize to float32 [0.0, 1.0] if not already
        if frames_rgb.max() > 1.0:
            frames_rgb = frames_rgb / 255.0

        frames_rgb = frames_rgb.astype(np.float32)

        if self.mode == "onnx":
            outputs = self.onnx_session.run([self.output_name], {self.input_name: frames_rgb})
            return outputs[0]
        elif self.mode == "tensorflow":
            import tensorflow as tf
            tensor = tf.convert_to_tensor(frames_rgb, dtype=tf.float32)
            preds = self.tf_model_fn(tensor)["output_0"]
            return preds.numpy()
        else:
            raise RuntimeError("Inference engine not initialized.")

    def predict_single(self, frame_rgb: np.ndarray) -> float:
        """Predicts probability for a single frame."""
        preds = self.predict_batch([frame_rgb])
        return float(preds[0][0])

inference_engine = InferenceEngine()
