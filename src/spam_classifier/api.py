"""FastAPI backend serving the spam classifier UI and JSON API."""

import json
import logging
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .config import METRICS_PATH, MODEL_PATH
from .predict import ModelFormatError, SpamClassifier

logger = logging.getLogger(__name__)

WEB_DIR = Path(__file__).resolve().parent / "web"


class PredictRequest(BaseModel):
    messages: list[str]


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
        results = app.state.classifier.predict_batch(texts)
        return [{"text": t, **r} for t, r in zip(texts, results)]

    @app.get("/metrics")
    def metrics() -> dict:
        path = app.state.metrics_path
        if not path.exists():
            raise HTTPException(status_code=404, detail="No metrics yet — train the model first.")
        return json.loads(path.read_text(encoding="utf-8"))

    app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(WEB_DIR / "index.html")

    return app


def serve(host: str = "127.0.0.1", port: int = 8000) -> None:
    import uvicorn

    uvicorn.run(create_app(), host=host, port=port)
