"""Train, compare, and persist the best spam-classification pipeline."""

import json
import logging
from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split

from .config import (
    CV_FOLDS,
    DATA_PATH,
    METRICS_PATH,
    MODEL_PATH,
    RANDOM_STATE,
    TEST_SIZE,
)
from .data import deduplicate, load_dataset
from .model import build_pipelines
from .predict import save_model
from .threshold import choose_threshold

logger = logging.getLogger(__name__)


def _require_rows_per_class(labels) -> None:
    if min((labels == 0).sum(), (labels == 1).sum()) < CV_FOLDS:
        raise ValueError(
            f"Training needs at least {CV_FOLDS} distinct ham and {CV_FOLDS} distinct "
            "spam messages in the training split."
        )


def _spam_scores(y_true, y_pred) -> dict[str, float]:
    return {
        "spam_f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "spam_precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "spam_recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
    }


def train(
    data_path: Path | str = DATA_PATH,
    model_path: Path | str = MODEL_PATH,
    metrics_path: Path | str = METRICS_PATH,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> dict:
    """Select a pipeline and threshold by CV, evaluate on held-out data, persist."""
    metrics_path = Path(metrics_path)

    logger.info("Loading dataset from %s", data_path)
    loaded = load_dataset(data_path)
    df = deduplicate(loaded)
    _require_rows_per_class(df["label"])

    X_train, X_test, y_train, y_test = train_test_split(
        df["message"],
        df["label"],
        test_size=test_size,
        random_state=random_state,
        stratify=df["label"],
    )
    _require_rows_per_class(y_train)
    logger.info("Train=%d Test=%d", len(X_train), len(X_test))

    pipelines = build_pipelines()
    folds = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=random_state)
    cv_proba, cv_f1, cv_scores = {}, {}, {}
    for name, pipe in pipelines.items():
        # Labels are 0/1, so column 1 is the spam probability.
        proba = cross_val_predict(pipe, X_train, y_train, cv=folds, method="predict_proba")[:, 1]
        y_pred = (proba >= 0.5).astype(int)
        cv_proba[name] = proba
        cv_f1[name] = f1_score(y_train, y_pred, zero_division=0)
        cv_scores[name] = _spam_scores(y_train, y_pred)
        logger.info("%s: cv %s", name, cv_scores[name])

    best_name = max(cv_f1, key=cv_f1.get)
    threshold = choose_threshold(y_train, cv_proba[best_name])
    best_pipe = pipelines[best_name].fit(X_train, y_train)

    y_pred = (best_pipe.predict_proba(X_test)[:, 1] >= threshold).astype(int)
    tn, fp, fn, tp = (int(n) for n in confusion_matrix(y_test, y_pred, labels=[0, 1]).ravel())
    print(f"\nBest model: {best_name} (threshold={threshold:.4f})")
    print("Held-out test results:")
    print(classification_report(y_test, y_pred, labels=[0, 1],
                                target_names=["ham", "spam"], zero_division=0))

    summary = {
        "best_model": best_name,
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        **_spam_scores(y_test, y_pred),
        "threshold": round(threshold, 4),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "cv": cv_scores,
        "dataset": {
            "rows_loaded": len(loaded),
            "duplicates_removed": len(loaded) - len(df),
            "train_size": len(X_train),
            "test_size": len(X_test),
        },
    }
    save_model(model_path, best_pipe, threshold=threshold, model_name=best_name)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("Saved model -> %s | metrics -> %s", model_path, metrics_path)
    return summary
