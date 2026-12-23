"""Save and load trained pipelines, and classify messages."""

from pathlib import Path

import joblib

from .config import MODEL_PATH
from .explain import explain_words

FORMAT_VERSION = 1


class ModelFormatError(ValueError):
    """The model file was not written by a compatible version."""


def save_model(path: Path | str, pipeline, threshold: float, model_name: str) -> None:
    """Persist a fitted pipeline together with its decision threshold."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "format_version": FORMAT_VERSION,
            "model_name": model_name,
            "pipeline": pipeline,
            "threshold": threshold,
        },
        path,
    )


class SpamClassifier:
    """Thin wrapper around a fitted pipeline and its decision threshold."""

    def __init__(self, pipeline, threshold: float = 0.5):
        self.pipeline = pipeline
        self.threshold = threshold

    @classmethod
    def load(cls, path: Path | str = MODEL_PATH) -> "SpamClassifier":
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(
                f"Model not found at {path}. Run `spam-classify train` first."
            )
        artifact = joblib.load(path)
        if not isinstance(artifact, dict) or artifact.get("format_version") != FORMAT_VERSION:
            raise ModelFormatError(
                f"Unsupported model format at {path}. Run `spam-classify train` to rebuild it."
            )
        return cls(artifact["pipeline"], artifact["threshold"])

    def _spam_probability(self, text: str) -> float:
        proba = self.pipeline.predict_proba([text])[0]
        # Class 1 == spam; classes_ gives column order.
        spam_idx = list(self.pipeline.classes_).index(1)
        return float(proba[spam_idx])

    def predict(self, text: str) -> dict:
        prob = self._spam_probability(text)
        return {
            "label": "SPAM" if prob >= self.threshold else "HAM",
            "spam_probability": round(prob, 4),
        }

    def predict_batch(self, texts: list[str]) -> list[dict]:
        return [self.predict(t) for t in texts]

    def explain(self, text: str) -> list[dict] | None:
        """Return per-word scores, or None if the model cannot be explained."""
        return explain_words(self.pipeline, text)
