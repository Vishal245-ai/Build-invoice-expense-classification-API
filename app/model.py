from pathlib import Path
from typing import Any

import joblib
from sklearn.exceptions import NotFittedError

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "invoice_classifier.joblib"


class ModelLoadError(RuntimeError):
    """Raised when the trained model cannot be loaded."""


class PredictionError(RuntimeError):
    """Raised when prediction fails after the model is loaded."""


class InvoiceClassifier:
    def __init__(self, model_path: Path = MODEL_PATH):
        self.model_path = model_path
        self.pipeline: Any | None = None

    def load(self) -> None:
        if not self.model_path.exists():
            raise ModelLoadError(
                f"Model file not found at {self.model_path}. Run `python train.py` first."
            )
        try:
            pipeline = joblib.load(self.model_path)
        except Exception as exc:
            raise ModelLoadError(f"Could not load model from {self.model_path}.") from exc

        if not hasattr(pipeline, "predict_proba") or not hasattr(pipeline, "classes_"):
            raise ModelLoadError("Loaded model does not support probability predictions.")

        self.pipeline = pipeline

    def predict(self, text: str) -> tuple[str, float]:
        if self.pipeline is None:
            self.load()

        if self.pipeline is None:
            raise ModelLoadError("Model is not loaded.")

        try:
            probabilities = self.pipeline.predict_proba([text])[0]
            best_index = probabilities.argmax()
            category = self.pipeline.classes_[best_index]
            confidence = round(float(probabilities[best_index]), 4)
            return category, confidence
        except NotFittedError as exc:
            raise ModelLoadError("Model is not fitted. Run `python train.py` again.") from exc
        except Exception as exc:
            raise PredictionError("Prediction failed.") from exc
