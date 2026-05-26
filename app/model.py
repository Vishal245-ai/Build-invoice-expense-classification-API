from pathlib import Path
from typing import Any

import joblib

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "invoice_classifier.joblib"


class InvoiceClassifier:
    def __init__(self, model_path: Path = MODEL_PATH):
        self.model_path = model_path
        self.pipeline: Any | None = None

    def load(self) -> None:
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Model file not found at {self.model_path}. Run `python train.py` first."
            )
        self.pipeline = joblib.load(self.model_path)

    def predict(self, text: str) -> tuple[str, float]:
        if self.pipeline is None:
            self.load()

        assert self.pipeline is not None
        probabilities = self.pipeline.predict_proba([text])[0]
        best_index = probabilities.argmax()
        category = self.pipeline.classes_[best_index]
        confidence = round(float(probabilities[best_index]), 4)
        return category, confidence
