"""FastAPI backend serving the spam classifier UI and JSON API."""

import json
import logging
import os
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .config import METRICS_PATH, MODEL_PATH
from .predict import ModelFormatError, SpamClassifier

logger = logging.getLogger(__name__)

WEB_DIR = Path(__file__).resolve().parent / "web"

# Keep in sync with the 422 message in web/app.js.
MAX_MESSAGES = 100
MAX_MESSAGE_CHARS = 5000

# Browsers may cache files but must check for a newer version each time.
_REVALIDATE = {"Cache-Control": "no-cache"}


class _RevalidatedStaticFiles(StaticFiles):
    def file_response(self, *args, **kwargs):
        response = super().file_response(*args, **kwargs)
        response.headers.update(_REVALIDATE)
        return response


class PredictRequest(BaseModel):
    messages: Annotated[
        list[Annotated[str, Field(max_length=MAX_MESSAGE_CHARS)]],
        Field(max_length=MAX_MESSAGES),
    ]
    explain: bool = False


def _explanation(classifier, text: str) -> list[dict] | None:
    words = classifier.explain(text)
    if words is None:
        return None
    return [{"word": w["word"], "score": round(w["score"], 4)} for w in words]


def _load_classifier(model_path):
    try:
        return SpamClassifier.load(model_path)
    except FileNotFoundError:
        return None
    except ModelFormatError as exc:
        logger.warning("%s", exc)
        return None


def create_app(classifier=None, model_path=MODEL_PATH, metrics_path=METRICS_PATH) -> FastAPI:
    app = FastAPI(title="Spam Classifier")
    app.state.classifier = classifier if classifier is not None else _load_classifier(model_path)
    app.state.metrics_path = Path(metrics_path)

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "model_loaded": app.state.classifier is not None}

    @app.post("/predict")
    def predict(req: PredictRequest) -> list[dict]:
        if app.state.classifier is None:
            raise HTTPException(
                status_code=503,
                detail="Model not trained — run `spam-classify train` first.",
            )
        texts = [m for m in req.messages if m.strip()]
        if not texts:
            raise HTTPException(status_code=400, detail="Provide at least one non-empty message.")
        classifier = app.state.classifier
        results = [{"text": t, **r} for t, r in zip(texts, classifier.predict_batch(texts))]
        if req.explain:
            for result in results:
                result["explanation"] = _explanation(classifier, result["text"])
        return results

    @app.get("/metrics")
    def metrics() -> dict:
        path = app.state.metrics_path
        if not path.exists():
            raise HTTPException(status_code=404, detail="No metrics yet — train the model first.")
        return json.loads(path.read_text(encoding="utf-8"))

    app.mount("/static", _RevalidatedStaticFiles(directory=WEB_DIR), name="static")

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(WEB_DIR / "index.html", headers=_REVALIDATE)

    return app


def serve() -> None:
    """Serve on SPAM_HOST:PORT, defaulting to 127.0.0.1:8000."""
    import uvicorn

    host = os.environ.get("SPAM_HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "8000"))
    uvicorn.run(create_app(), host=host, port=port)


if __name__ == "__main__":
    serve()
