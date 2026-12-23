# Model and Evaluation Upgrade Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Ship a stronger spam model whose scores are free of duplicate leakage and test-set selection.

**Architecture:** Pipelines own their preprocessing and accept raw text. Training deduplicates, selects the model and threshold by cross-validation on the training split, and evaluates once on held-out data. A versioned artifact carries the pipeline and threshold to the CLI and API.

**Tech Stack:** Python, scikit-learn 1.5.1, pandas, joblib, FastAPI, pytest.

**Spec:** `docs/superpowers/specs/2026-12-23-model-evaluation-upgrade-design.md`

## Global Constraints

- Python `>=3.10`; add no dependencies and change no pins.
- Keep CLI commands, API response shapes, and web UI files unchanged.
- Keep `best_model`, `accuracy`, `spam_f1`, `spam_precision`, and `spam_recall` in `metrics.json`.
- Files, comments, and commit messages are in English.
- Work on branch `feature/model-evaluation-upgrade`. Run commands from the repo root in Git Bash.
- `models/` is gitignored; never commit it.

---

## Task 1: Stop training runs from overwriting the real metrics

**Files:**
- Create: `tests/conftest.py`
- Modify: `tests/test_cli.py`
- Modify: `tests/test_train.py`
- Modify: `src/spam_classifier/cli.py`

**Interfaces:**
- Consumes: nothing.
- Produces: pytest fixture `learnable_csv` (path to a 30-row CSV of distinct messages); CLI writes `metrics.json` beside `--model` when `--metrics` is omitted.

- [ ] **Step 1: Write the failing tests**

Write the complete file `tests/conftest.py`:

```python
import pytest


@pytest.fixture
def learnable_csv(tmp_path):
    """A small, separable dataset whose messages survive deduplication."""
    rows = ["v1,v2,,,"]
    for i in range(15):
        rows.append(f'spam,"free money prize winner click now claim cash {i}",,,')
        rows.append(f'ham,"hey are we meeting for lunch tomorrow at noon {i}",,,')
    csv = tmp_path / "spam.csv"
    csv.write_text("\n".join(rows) + "\n", encoding="latin-1")
    return csv
```

Write the complete file `tests/test_cli.py`:

```python
from spam_classifier.cli import main


def _train(csv, model):
    return main(["train", "--data", str(csv), "--model", str(model),
                 "--test-size", "0.4", "--seed", "0"])


def test_train_then_predict_message(tmp_path, learnable_csv, capsys):
    model = tmp_path / "m.joblib"
    assert _train(learnable_csv, model) == 0
    assert model.exists()
    capsys.readouterr()

    rc = main(["predict", "free money prize winner click now claim cash 99",
               "--model", str(model)])
    assert rc == 0
    assert "[SPAM]" in capsys.readouterr().out


def test_train_writes_metrics_beside_custom_model(tmp_path, learnable_csv):
    model = tmp_path / "custom" / "m.joblib"
    assert _train(learnable_csv, model) == 0
    assert (tmp_path / "custom" / "metrics.json").exists()


def test_predict_from_file(tmp_path, learnable_csv, capsys):
    model = tmp_path / "m.joblib"
    _train(learnable_csv, model)
    capsys.readouterr()
    msgs = tmp_path / "msgs.txt"
    msgs.write_text("free prize now\nsee you tomorrow\n", encoding="utf-8")

    rc = main(["predict", "--file", str(msgs), "--model", str(model)])
    assert rc == 0
    out = capsys.readouterr().out
    assert out.count("[SPAM]") + out.count("[HAM]") == 2


def test_predict_without_model_errors(tmp_path, capsys):
    rc = main(["predict", "hello", "--model", str(tmp_path / "none.joblib")])
    assert rc != 0
    assert "Error" in capsys.readouterr().err
```

Write the complete file `tests/test_train.py`:

```python
import json

from spam_classifier.predict import SpamClassifier
from spam_classifier.train import train


def _train(csv, out_dir):
    return train(
        data_path=csv,
        model_path=out_dir / "pipe.joblib",
        metrics_path=out_dir / "metrics.json",
        test_size=0.4,
        random_state=0,
    )


def test_train_writes_artifacts_and_returns_summary(tmp_path, learnable_csv):
    out_dir = tmp_path / "models"
    summary = _train(learnable_csv, out_dir)

    assert (out_dir / "pipe.joblib").exists()
    assert json.loads((out_dir / "metrics.json").read_text()) == summary
    for key in ("accuracy", "spam_f1", "spam_precision", "spam_recall"):
        assert 0.0 <= summary[key] <= 1.0


def test_trained_model_is_usable(tmp_path, learnable_csv):
    _train(learnable_csv, tmp_path)
    clf = SpamClassifier.load(tmp_path / "pipe.joblib")
    assert clf.predict("free money prize winner click now claim cash 99")["label"] == "SPAM"
    assert clf.predict("hey are we meeting for lunch tomorrow at noon 99")["label"] == "HAM"
```

- [ ] **Step 2: Run them to verify they fail**

Run: `venv/Scripts/python.exe -m pytest tests/test_cli.py tests/test_train.py -v`
Expected: `test_train_writes_metrics_beside_custom_model` fails; the others pass. This run overwrites the real `models/metrics.json` one last time; Task 7 regenerates it.

- [ ] **Step 3: Implement**

In `src/spam_classifier/cli.py`, replace:

```python
from .config import DATA_PATH, METRICS_PATH, MODEL_PATH
```

with:

```python
from .config import DATA_PATH, MODEL_PATH
```

In `src/spam_classifier/cli.py`, replace:

```python
    t.add_argument("--metrics", default=str(METRICS_PATH))
```

with:

```python
    t.add_argument("--metrics", default=None,
                   help="Metrics output path (default: metrics.json beside --model)")
```

In `src/spam_classifier/cli.py`, replace:

```python
        metrics_path=args.metrics,
```

with:

```python
        metrics_path=args.metrics or Path(args.model).with_name("metrics.json"),
```

- [ ] **Step 4: Run the full suite**

Run: `venv/Scripts/python.exe -m pytest -q`
Expected: `35 passed`

- [ ] **Step 5: Commit**

```bash
git add tests/conftest.py tests/test_cli.py tests/test_train.py src/spam_classifier/cli.py
git commit -m "fix: write metrics beside the trained model by default" -m "Co-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>"
```

---

## Task 2: Deduplicate the dataset

**Files:**
- Modify: `tests/test_data.py`
- Modify: `src/spam_classifier/data.py`

**Interfaces:**
- Consumes: `clean_text(text: str) -> str`.
- Produces: `deduplicate(df: pd.DataFrame) -> pd.DataFrame` in `data.py`. Task 6 calls it from `train`.

- [ ] **Step 1: Write the failing tests**

In `tests/test_data.py`, replace:

```python
from spam_classifier.data import load_dataset
```

with:

```python
from spam_classifier.data import deduplicate, load_dataset
```

In `tests/test_data.py`, replace:

```python
    p.write_text("v1,v2\nbogus,hello there\n", encoding="latin-1")
    with pytest.raises(ValueError):
        load_dataset(p)
```

with:

```python
    p.write_text("v1,v2\nbogus,hello there\n", encoding="latin-1")
    with pytest.raises(ValueError):
        load_dataset(p)


def test_deduplicate_ignores_case_and_punctuation_and_keeps_original_text():
    df = pd.DataFrame({"label": [1, 1, 0],
                       "message": ["WIN cash!!!", "win cash", "See you."]})
    out = deduplicate(df)
    assert out["message"].tolist() == ["WIN cash!!!", "See you."]
    assert out.index.tolist() == [0, 1]


def test_deduplicate_warns_on_conflicting_labels_and_keeps_first(caplog):
    df = pd.DataFrame({"label": [1, 0], "message": ["Call me", "call me!"]})
    with caplog.at_level("WARNING"):
        out = deduplicate(df)
    assert out["label"].tolist() == [1]
    assert "1 duplicated message(s) with conflicting labels" in caplog.text
```

- [ ] **Step 2: Run them to verify they fail**

Run: `venv/Scripts/python.exe -m pytest tests/test_data.py -v`
Expected: collection error, `cannot import name 'deduplicate'`.

- [ ] **Step 3: Implement**

In `src/spam_classifier/data.py`, replace:

```python
"""Load and normalize the SMS spam dataset."""

from pathlib import Path

import pandas as pd

from .config import DATA_PATH
```

with:

```python
"""Load and normalize the SMS spam dataset."""

import logging
from pathlib import Path

import pandas as pd

from .config import DATA_PATH
from .preprocessing import clean_text

logger = logging.getLogger(__name__)
```

In `src/spam_classifier/data.py`, replace:

```python
    df["message"] = df["message"].astype(str)
    return df.reset_index(drop=True)
```

with:

```python
    df["message"] = df["message"].astype(str)
    return df.reset_index(drop=True)


def deduplicate(df: pd.DataFrame) -> pd.DataFrame:
    """Keep the first row per normalized message, preserving its original text."""
    key = df["message"].map(clean_text)
    conflicts = int((df["label"].groupby(key).nunique() > 1).sum())
    if conflicts:
        logger.warning(
            "Found %d duplicated message(s) with conflicting labels; keeping the first",
            conflicts,
        )
    return df[~key.duplicated()].reset_index(drop=True)
```

- [ ] **Step 4: Run the full suite**

Run: `venv/Scripts/python.exe -m pytest -q`
Expected: `37 passed`

- [ ] **Step 5: Commit**

```bash
git add tests/test_data.py src/spam_classifier/data.py
git commit -m "feat: add dataset deduplication" -m "Co-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>"
```

---

## Task 3: Choose a precision-constrained threshold

**Files:**
- Create: `tests/test_threshold.py`
- Modify: `src/spam_classifier/config.py`
- Create: `src/spam_classifier/threshold.py`

**Interfaces:**
- Consumes: nothing.
- Produces: `choose_threshold(y_true, spam_proba, min_precision: float = MIN_PRECISION) -> float` in `threshold.py`; `MIN_PRECISION = 0.98` in `config.py`.

- [ ] **Step 1: Write the failing tests**

Write the complete file `tests/test_threshold.py`:

```python
import pytest

from spam_classifier.threshold import choose_threshold


def test_maximizes_recall_within_precision_limit():
    # 0.6 reaches recall 2/3 at precision 1.0; going lower admits a ham.
    y = [0, 0, 1, 0, 1, 1]
    proba = [0.1, 0.2, 0.3, 0.5, 0.6, 0.9]
    assert choose_threshold(y, proba, min_precision=0.98) == pytest.approx(0.6)


def test_lower_precision_limit_allows_more_recall():
    y = [0, 0, 1, 0, 1, 1]
    proba = [0.1, 0.2, 0.3, 0.5, 0.6, 0.9]
    assert choose_threshold(y, proba, min_precision=0.7) == pytest.approx(0.3)


def test_tie_uses_higher_threshold():
    # 0.4 and 0.8 both have recall 1.0 and precision >= 0.5.
    assert choose_threshold([0, 0, 1], [0.1, 0.4, 0.8], min_precision=0.5) == pytest.approx(0.8)


def test_falls_back_to_best_f1_when_precision_is_unreachable():
    # The top score is ham, so precision never reaches 0.98.
    y = [0, 1, 1, 0]
    proba = [0.1, 0.6, 0.7, 0.9]
    assert choose_threshold(y, proba, min_precision=0.98) == pytest.approx(0.6)
```

- [ ] **Step 2: Run them to verify they fail**

Run: `venv/Scripts/python.exe -m pytest tests/test_threshold.py -v`
Expected: collection error, `No module named 'spam_classifier.threshold'`.

- [ ] **Step 3: Implement**

In `src/spam_classifier/config.py`, replace:

```python
TEST_SIZE = 0.2
```

with:

```python
TEST_SIZE = 0.2
MIN_PRECISION = 0.98  # target spam precision when choosing the threshold
```

Write the complete file `src/spam_classifier/threshold.py`:

```python
"""Choose the spam probability at which a message is labelled spam."""

import numpy as np
from sklearn.metrics import precision_recall_curve

from .config import MIN_PRECISION


def choose_threshold(y_true, spam_proba, min_precision: float = MIN_PRECISION) -> float:
    """Maximize recall subject to min_precision, or F1 if that is unreachable.

    Ties go to the higher threshold. A message is spam when proba >= threshold.
    """
    precision, recall, thresholds = precision_recall_curve(y_true, spam_proba)
    # The curve's final point (precision 1, recall 0) has no threshold.
    precision, recall = precision[:-1], recall[:-1]

    eligible = precision >= min_precision
    if eligible.any():
        score = np.where(eligible, recall, -1.0)
    else:
        total = precision + recall
        score = np.divide(2 * precision * recall, total,
                          out=np.zeros_like(total), where=total > 0)

    # Thresholds are ascending, so the last best score has the highest one.
    return float(thresholds[np.flatnonzero(score == score.max())[-1]])
```

- [ ] **Step 4: Run the full suite**

Run: `venv/Scripts/python.exe -m pytest -q`
Expected: `41 passed`

- [ ] **Step 5: Commit**

```bash
git add tests/test_threshold.py src/spam_classifier/config.py src/spam_classifier/threshold.py
git commit -m "feat: add precision-constrained threshold selection" -m "Co-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>"
```

---

## Task 4: Move preprocessing into the pipelines and add the n-gram model

**Files:**
- Modify: `tests/test_model.py`
- Modify: `src/spam_classifier/model.py`
- Modify: `src/spam_classifier/train.py`
- Modify: `src/spam_classifier/predict.py`

**Interfaces:**
- Consumes: `clean_text(text: str) -> str`.
- Produces: `build_pipelines() -> dict[str, Pipeline]` with keys `naive_bayes`, `logistic_regression`, `logistic_regression_ngrams`. Every pipeline accepts raw text and has steps `tfidf` and `clf`.

- [ ] **Step 1: Write the failing tests**

In `tests/test_model.py`, replace:

```python
def test_returns_both_pipelines():
    pipes = build_pipelines()
    assert set(pipes) == {"naive_bayes", "logistic_regression"}
```

with:

```python
def test_returns_all_candidates():
    assert set(build_pipelines()) == {
        "naive_bayes", "logistic_regression", "logistic_regression_ngrams",
    }


def test_baselines_clean_raw_text():
    for name in ("naive_bayes", "logistic_regression"):
        analyze = build_pipelines()[name].named_steps["tfidf"].build_analyzer()
        assert analyze("FR-EE prize!!!") == ["free", "prize"]


def test_ngram_model_keeps_symbols():
    pipe = build_pipelines()["logistic_regression_ngrams"]
    pipe.fit(["WIN £100!!!", "see you tomorrow"], [1, 0])
    features = pipe.named_steps["tfidf"].get_feature_names_out()
    assert any("£" in f for f in features)
    assert any("!" in f for f in features)
```

- [ ] **Step 2: Run them to verify they fail**

Run: `venv/Scripts/python.exe -m pytest tests/test_model.py -v`
Expected: the three new tests fail (missing candidate, uncleaned text, `KeyError`).

- [ ] **Step 3: Implement**

Write the complete file `src/spam_classifier/model.py`:

```python
"""Factory for the candidate classification pipelines."""

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline

from .config import RANDOM_STATE, TFIDF_KWARGS
from .preprocessing import clean_text


def _baseline_tfidf() -> TfidfVectorizer:
    return TfidfVectorizer(preprocessor=clean_text, **TFIDF_KWARGS)


def _ngram_tfidf() -> FeatureUnion:
    """Word n-grams plus character n-grams, which keep punctuation and symbols."""
    return FeatureUnion(
        [
            ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
            (
                "char",
                TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True),
            ),
        ]
    )


def build_pipelines() -> dict[str, Pipeline]:
    """Return named, unfitted candidate pipelines that accept raw text."""
    return {
        "naive_bayes": Pipeline([("tfidf", _baseline_tfidf()), ("clf", MultinomialNB())]),
        "logistic_regression": Pipeline(
            [
                ("tfidf", _baseline_tfidf()),
                (
                    "clf",
                    LogisticRegression(
                        class_weight="balanced",
                        max_iter=1000,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "logistic_regression_ngrams": Pipeline(
            [
                ("tfidf", _ngram_tfidf()),
                (
                    "clf",
                    LogisticRegression(
                        C=10,
                        class_weight="balanced",
                        max_iter=2000,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
    }
```

In `src/spam_classifier/train.py`, delete:

```python
    df["message"] = df["message"].apply(clean_text)
```

In `src/spam_classifier/train.py`, delete:

```python
from .preprocessing import clean_text
```

In `src/spam_classifier/predict.py`, delete:

```python
from .preprocessing import clean_text
```

In `src/spam_classifier/predict.py`, replace:

```python
    def _spam_probability(self, cleaned: str) -> float:
        proba = self.pipeline.predict_proba([cleaned])[0]
```

with:

```python
    def _spam_probability(self, text: str) -> float:
        proba = self.pipeline.predict_proba([text])[0]
```

In `src/spam_classifier/predict.py`, replace:

```python
        cleaned = clean_text(text)
        prob = self._spam_probability(cleaned)
```

with:

```python
        prob = self._spam_probability(text)
```

- [ ] **Step 4: Run the full suite**

Run: `venv/Scripts/python.exe -m pytest -q`
Expected: `43 passed`

- [ ] **Step 5: Commit**

```bash
git add tests/test_model.py src/spam_classifier/model.py src/spam_classifier/train.py src/spam_classifier/predict.py
git commit -m "feat: add n-gram model and move preprocessing into pipelines" -m "Co-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>"
```

---

## Task 5: Version the model artifact and store its threshold

**Files:**
- Modify: `tests/test_predict.py`
- Modify: `tests/test_cli.py`
- Modify: `tests/test_api.py`
- Modify: `src/spam_classifier/predict.py`
- Modify: `src/spam_classifier/train.py`
- Modify: `src/spam_classifier/cli.py`
- Modify: `src/spam_classifier/api.py`

**Interfaces:**
- Consumes: pipelines that accept raw text (Task 4).
- Produces, in `predict.py`: `ModelFormatError(ValueError)`; `save_model(path, pipeline, threshold: float, model_name: str) -> None`; `SpamClassifier(pipeline, threshold: float = 0.5)`; `SpamClassifier.load(path)`.

- [ ] **Step 1: Write the failing tests**

In `tests/test_predict.py`, replace:

```python
from spam_classifier.predict import SpamClassifier
```

with:

```python
from spam_classifier.predict import ModelFormatError, SpamClassifier, save_model
```

In `tests/test_predict.py`, replace:

```python
    path = tmp_path / "m.joblib"
    joblib.dump(clf.pipeline, path)
    loaded = SpamClassifier.load(path)
    assert loaded.predict("free prize now")["label"] in {"SPAM", "HAM"}
```

with:

```python
    path = tmp_path / "models" / "m.joblib"
    save_model(path, clf.pipeline, threshold=0.7, model_name="logistic_regression")
    loaded = SpamClassifier.load(path)
    assert loaded.threshold == 0.7
    assert loaded.predict("free prize now") == SpamClassifier(clf.pipeline, 0.7).predict("free prize now")


def test_threshold_controls_label():
    pipeline = _fitted_classifier().pipeline
    text = "free money click here"
    assert SpamClassifier(pipeline, threshold=0.0).predict(text)["label"] == "SPAM"
    assert SpamClassifier(pipeline, threshold=1.0).predict(text)["label"] == "HAM"


def test_load_rejects_old_bare_pipeline(tmp_path):
    path = tmp_path / "old.joblib"
    joblib.dump(_fitted_classifier().pipeline, path)
    with pytest.raises(ModelFormatError, match="spam-classify train"):
        SpamClassifier.load(path)
```

In `tests/test_cli.py`, replace:

```python
from spam_classifier.cli import main
```

with:

```python
import joblib

from spam_classifier.cli import main
```

In `tests/test_cli.py`, replace:

```python
def test_predict_without_model_errors(
```

with:

```python
def test_predict_with_old_model_format_errors(tmp_path, capsys):
    model = tmp_path / "old.joblib"
    joblib.dump("not a model artifact", model)
    assert main(["predict", "hello", "--model", str(model)]) == 1
    assert "spam-classify train" in capsys.readouterr().err


def test_predict_without_model_errors(
```

In `tests/test_api.py`, replace:

```python
import json

from fastapi
```

with:

```python
import json

import joblib
from fastapi
```

In `tests/test_api.py`, replace:

```python
def test_metrics_returns_json(
```

with:

```python
def test_old_model_format_is_treated_as_not_loaded(tmp_path):
    model = tmp_path / "old.joblib"
    joblib.dump(_fitted_classifier().pipeline, model)
    client = TestClient(create_app(model_path=model))
    assert client.get("/health").json()["model_loaded"] is False
    assert client.post("/predict", json={"messages": ["hello"]}).status_code == 503


def test_metrics_returns_json(
```

- [ ] **Step 2: Run them to verify they fail**

Run: `venv/Scripts/python.exe -m pytest tests/test_predict.py tests/test_cli.py tests/test_api.py -v`
Expected: `tests/test_predict.py` has a collection error (`cannot import name 'ModelFormatError'`). Run without that file, the CLI and API old-format tests fail.

- [ ] **Step 3: Implement**

Write the complete file `src/spam_classifier/predict.py`:

```python
"""Save and load trained pipelines, and classify messages."""

from pathlib import Path

import joblib

from .config import MODEL_PATH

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
```

In `src/spam_classifier/train.py`, replace:

```python
import joblib
import json
```

with:

```python
import json
```

In `src/spam_classifier/train.py`, replace:

```python
from .model import build_pipelines
```

with:

```python
from .model import build_pipelines
from .predict import save_model
```

In `src/spam_classifier/train.py`, replace:

```python
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipe, model_path)
```

with:

```python
    save_model(model_path, best_pipe, threshold=0.5, model_name=best_name)
```

In `src/spam_classifier/cli.py`, replace:

```python
from .predict import SpamClassifier
```

with:

```python
from .predict import ModelFormatError, SpamClassifier
```

In `src/spam_classifier/cli.py`, replace:

```python
    except FileNotFoundError as exc:
```

with:

```python
    except (FileNotFoundError, ModelFormatError) as exc:
```

In `src/spam_classifier/api.py`, replace:

```python
import json
from pathlib
```

with:

```python
import json
import logging
from pathlib
```

In `src/spam_classifier/api.py`, replace:

```python
from .predict import SpamClassifier
```

with:

```python
from .predict import ModelFormatError, SpamClassifier

logger = logging.getLogger(__name__)
```

In `src/spam_classifier/api.py`, replace:

```python
    except FileNotFoundError:
        return None
```

with:

```python
    except FileNotFoundError:
        return None
    except ModelFormatError as exc:
        logger.warning("%s", exc)
        return None
```

- [ ] **Step 4: Run the full suite**

Run: `venv/Scripts/python.exe -m pytest -q`
Expected: `47 passed`

- [ ] **Step 5: Commit**

```bash
git add tests/test_predict.py tests/test_cli.py tests/test_api.py src/spam_classifier/predict.py src/spam_classifier/train.py src/spam_classifier/cli.py src/spam_classifier/api.py
git commit -m "feat: store the decision threshold in a versioned model artifact" -m "Co-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>"
```

---

## Task 6: Select by cross-validation and evaluate once on held-out data

**Files:**
- Modify: `tests/test_train.py`
- Modify: `src/spam_classifier/config.py`
- Modify: `src/spam_classifier/train.py`

**Interfaces:**
- Consumes: `deduplicate(df)` (Task 2), `choose_threshold(y_true, spam_proba)` (Task 3), `build_pipelines()` (Task 4), `save_model(path, pipeline, threshold, model_name)` (Task 5).
- Produces: `train(...)` with its signature unchanged; its returned dict equals `metrics.json` and adds `threshold`, `confusion_matrix`, `cv`, and `dataset`.

- [ ] **Step 1: Write the failing tests**

In `tests/test_train.py`, replace:

```python
import json

from spam_classifier.predict
```

with:

```python
import json

import pytest

from spam_classifier.model import build_pipelines
from spam_classifier.predict
```

In `tests/test_train.py`, replace:

```python
def test_trained_model_is_usable(
```

with:

```python
def test_summary_describes_selection_and_evaluation(tmp_path, learnable_csv):
    summary = _train(learnable_csv, tmp_path)

    assert set(summary["cv"]) == set(build_pipelines())
    best_f1 = max(scores["spam_f1"] for scores in summary["cv"].values())
    assert summary["cv"][summary["best_model"]]["spam_f1"] == best_f1

    assert summary["dataset"] == {
        "rows_loaded": 30, "duplicates_removed": 0, "train_size": 18, "test_size": 12,
    }
    assert set(summary["confusion_matrix"]) == {"tn", "fp", "fn", "tp"}
    assert sum(summary["confusion_matrix"].values()) == 12

    clf = SpamClassifier.load(tmp_path / "pipe.joblib")
    assert summary["threshold"] == round(clf.threshold, 4)


def test_duplicates_are_removed_before_splitting(tmp_path, learnable_csv):
    with learnable_csv.open("a", encoding="latin-1") as f:
        f.write('spam,"FREE money prize winner click now claim cash 0!!!",,,\n')
    summary = _train(learnable_csv, tmp_path)
    assert summary["dataset"]["rows_loaded"] == 31
    assert summary["dataset"]["duplicates_removed"] == 1


def test_too_few_rows_per_class_raises(tmp_path):
    csv = tmp_path / "small.csv"
    csv.write_text("v1,v2\nspam,free cash\nham,see you\nham,thanks\n", encoding="latin-1")
    with pytest.raises(ValueError, match="at least 5"):
        _train(csv, tmp_path)


def test_trained_model_is_usable(
```

- [ ] **Step 2: Run them to verify they fail**

Run: `venv/Scripts/python.exe -m pytest tests/test_train.py -v`
Expected: the three new tests fail (`KeyError` for the new fields; no "at least 5" error).

- [ ] **Step 3: Implement**

In `src/spam_classifier/config.py`, replace:

```python
TEST_SIZE = 0.2
```

with:

```python
TEST_SIZE = 0.2
CV_FOLDS = 5
```

Write the complete file `src/spam_classifier/train.py`:

```python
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
```

- [ ] **Step 4: Run the full suite**

Run: `venv/Scripts/python.exe -m pytest -q`
Expected: `50 passed`

- [ ] **Step 5: Commit**

```bash
git add tests/test_train.py src/spam_classifier/config.py src/spam_classifier/train.py
git commit -m "feat: select model and threshold by cross-validation" -m "Co-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>"
```

---

## Task 7: Document, retrain, and verify

**Files:**
- Modify: `README.md`

**Interfaces:**
- Consumes: everything above.
- Produces: updated documentation and a regenerated local `models/` directory.

- [ ] **Step 1: Update the README**

In `README.md`, replace:

```markdown
Classifies SMS messages as **spam** or **ham** using TF-IDF features and
scikit-learn. Trains and compares Multinomial Naive Bayes and Logistic
Regression, then persists the better model (by spam-class F1) as a single
pipeline artifact.
```

with:

```markdown
Classifies SMS messages as **spam** or **ham** using TF-IDF features and
scikit-learn. Compares two baselines (Multinomial Naive Bayes and Logistic
Regression) with a word + character n-gram Logistic Regression, then persists
the best model by cross-validated spam F1 together with its decision threshold.
```

In `README.md`, replace:

```markdown
Predict a single message:
```

with:

```markdown
Metrics are written beside the model, so `--model path/to/model.joblib` also
writes `path/to/metrics.json` unless `--metrics` is given. Models saved before the
versioned format must be retrained.

Predict a single message:
```

In `README.md`, replace:

```markdown
1. `data.load_dataset` reads `spam.csv`, drops junk columns, maps `ham/spam` → `0/1`.
2. `preprocessing.clean_text` lowercases and strips non-alphanumeric characters.
3. `model.build_pipelines` builds TF-IDF + (NB | LogReg) pipelines.
4. `train.train` does a stratified split, fits both, and saves the best by spam F1.
5. `predict.SpamClassifier` loads the saved pipeline and classifies new messages.
```

with:

```markdown
1. `data.load_dataset` reads `spam.csv`, drops junk columns, maps `ham/spam` → `0/1`.
2. `data.deduplicate` removes repeated messages so none appear in both train and test.
3. `model.build_pipelines` builds the candidates. Each accepts raw text; the
   baselines clean it, while the n-gram model keeps punctuation and symbols.
4. `train.train` makes a stratified split, then compares candidates with 5-fold
   cross-validation on the training split only.
5. `threshold.choose_threshold` picks the threshold with the highest recall at 98%
   or better cross-validated precision, falling back to the best F1.
6. The selected model is evaluated once on the held-out test split and saved.
7. `predict.SpamClassifier` loads the model with its threshold and classifies messages.
```

- [ ] **Step 2: Train on the real dataset**

Run: `venv/Scripts/python.exe -m spam_classifier.cli train && cat models/metrics.json`
Expected: `best_model` is `logistic_regression_ngrams`; its `cv` spam F1 is at least 0.94 (trial run: 0.9634, with held-out spam F1 0.9603 and threshold 0.512); 431 duplicates removed.

- [ ] **Step 3: Verify that tests leave `models/` unchanged**

```bash
sha256sum models/* > /tmp/models.sha256
venv/Scripts/python.exe -m pytest -q
sha256sum -c /tmp/models.sha256
```

Expected: `50 passed`, then `OK` for both model files.

- [ ] **Step 4: Verify the CLI**

Run: `venv/Scripts/python.exe -m spam_classifier.cli predict --file test_messages.txt`
Expected: the two meeting/class questions are `[HAM]`; the other four are `[SPAM]`.

- [ ] **Step 5: Verify the API and web UI**

Start `venv/Scripts/spam-serve.exe`. `GET /health` must report `"model_loaded": true`.
Open http://127.0.0.1:8000 and check the metrics panel, one single classification,
and one batch classification. Stop the server afterwards.

- [ ] **Step 6: Commit**

```bash
git add README.md
git commit -m "docs: describe the new training and evaluation process" -m "Co-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>"
```
