# CI, Docker, and Public Demo Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make the project automatically verified, runnable with Docker, and ready to deploy as a public demo.

**Architecture:** The existing FastAPI app gains input limits and environment settings. A multi-stage image trains the model at build time and ships only the app and model. CI tests the code, the real model, and the image; Render deploys `main` after CI passes.

**Tech Stack:** FastAPI, Docker, GitHub Actions, Render Blueprint, matplotlib, pytest.

**Spec:** `docs/superpowers/specs/2026-12-23-ci-docker-demo-design.md`

## Global Constraints

- Add no dependencies. Do not change the model, threshold, or training.
- Limits: 100 messages, 5000 characters each. Local defaults stay `127.0.0.1:8000`.
- The runtime image runs as non-root, excludes the dataset, and works within 512 MB.
- The README contains no placeholder demo link.
- Run commands from the repo root in Git Bash, on branch `feature/ci-docker-demo`.

---

## Task 1: Harden the server for public use

**Files:**
- Modify: `tests/test_api.py`
- Modify: `src/spam_classifier/api.py`
- Modify: `src/spam_classifier/web/app.js`
- Modify: `src/spam_classifier/web/index.html`
- Modify: `src/spam_classifier/web/style.css`

**Interfaces:**
- Consumes: nothing new.
- Produces: `serve()` configured by `SPAM_HOST` and `PORT`; `python -m spam_classifier.api`; `/predict` limits `MAX_MESSAGES = 100` and `MAX_MESSAGE_CHARS = 5000` (422 when exceeded).

- [ ] **Step 1: Write the failing tests**

In `tests/test_api.py`, replace:

```python
from spam_classifier.api import create_app
```

with:

```python
from spam_classifier.api import create_app, serve
```

In `tests/test_api.py`, replace:

```python
def test_predict_empty_is_400(
```

with:

```python
def test_predict_accepts_input_at_the_limits():
    client = TestClient(create_app(classifier=_fitted_classifier()))
    r = client.post("/predict", json={"messages": ["a" * 5000] * 100})
    assert r.status_code == 200
    assert len(r.json()) == 100


def test_predict_rejects_input_over_the_limits():
    client = TestClient(create_app(classifier=_fitted_classifier()))
    assert client.post("/predict", json={"messages": ["hi"] * 101}).status_code == 422
    assert client.post("/predict", json={"messages": ["a" * 5001]}).status_code == 422


def test_web_files_are_revalidated():
    client = TestClient(create_app(classifier=_fitted_classifier()))
    assert client.get("/").headers["cache-control"] == "no-cache"
    script = client.get("/static/app.js")
    assert script.headers["cache-control"] == "no-cache"
    again = client.get("/static/app.js", headers={"If-None-Match": script.headers["etag"]})
    assert again.status_code == 304


def _capture_serve(monkeypatch):
    calls = {}
    monkeypatch.setattr("uvicorn.run", lambda app, **kwargs: calls.update(kwargs))
    serve()
    return calls


def test_serve_defaults_to_localhost(monkeypatch):
    monkeypatch.delenv("SPAM_HOST", raising=False)
    monkeypatch.delenv("PORT", raising=False)
    assert _capture_serve(monkeypatch) == {"host": "127.0.0.1", "port": 8000}


def test_serve_reads_environment(monkeypatch):
    monkeypatch.setenv("SPAM_HOST", "0.0.0.0")
    monkeypatch.setenv("PORT", "10000")
    assert _capture_serve(monkeypatch) == {"host": "0.0.0.0", "port": 10000}


def test_predict_empty_is_400(
```

- [ ] **Step 2: Run them to verify they fail**

Run: `venv/Scripts/python.exe -m pytest tests/test_api.py -v`
Expected: the limit, cache-header, and environment tests fail.

- [ ] **Step 3: Implement**

In `src/spam_classifier/api.py`, replace:

```python
import json
import logging
from pathlib import Path
```

with:

```python
import json
import logging
import os
from pathlib import Path
from typing import Annotated
```

In `src/spam_classifier/api.py`, replace:

```python
from pydantic import BaseModel
```

with:

```python
from pydantic import BaseModel, Field
```

In `src/spam_classifier/api.py`, replace:

```python
WEB_DIR = Path(__file__).resolve().parent / "web"
```

with:

```python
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
```

In `src/spam_classifier/api.py`, replace:

```python
    messages: list[str]
```

with:

```python
    messages: Annotated[
        list[Annotated[str, Field(max_length=MAX_MESSAGE_CHARS)]],
        Field(max_length=MAX_MESSAGES),
    ]
```

In `src/spam_classifier/api.py`, replace:

```python
    app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")
```

with:

```python
    app.mount("/static", _RevalidatedStaticFiles(directory=WEB_DIR), name="static")
```

In `src/spam_classifier/api.py`, replace:

```python
        return FileResponse(WEB_DIR / "index.html")
```

with:

```python
        return FileResponse(WEB_DIR / "index.html", headers=_REVALIDATE)
```

In `src/spam_classifier/api.py`, replace:

```python
def serve(host: str = "127.0.0.1", port: int = 8000) -> None:
    import uvicorn

    uvicorn.run(create_app(), host=host, port=port)
```

with:

```python
def serve() -> None:
    """Serve on SPAM_HOST:PORT, defaulting to 127.0.0.1:8000."""
    import uvicorn

    host = os.environ.get("SPAM_HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "8000"))
    uvicorn.run(create_app(), host=host, port=port)


if __name__ == "__main__":
    serve()
```

In `src/spam_classifier/web/app.js`, replace:

```javascript
  if (!res.ok) {
```

with:

```javascript
  if (res.status === 422) {
    throw new Error("Send up to 100 messages of 5,000 characters each.");
  }
  if (!res.ok) {
```

In `src/spam_classifier/web/index.html`, replace:

```html
    <h1>📧 Spam Classifier</h1>
```

with:

```html
    <h1>📧 Spam Classifier</h1>
    <p class="note">Messages are not stored, but please do not paste sensitive information.</p>
```

Append to `src/spam_classifier/web/style.css`:

```css
.note { text-align: center; font-size: .85rem; color: #595959; }
```

- [ ] **Step 4: Run the full suite**

Run: `venv/Scripts/python.exe -m pytest -q`
Expected: `71 passed`

- [ ] **Step 5: Commit**

```bash
git add tests/test_api.py src/spam_classifier/api.py src/spam_classifier/web/app.js src/spam_classifier/web/index.html src/spam_classifier/web/style.css
git commit -m "feat: add input limits, cache revalidation, and server settings" -m "Co-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>"
```

---

## Task 2: Generate result charts

**Files:**
- Create: `tests/test_plot_results.py`
- Create: `scripts/plot_results.py`

**Interfaces:**
- Consumes: `metrics.json` with `best_model`, `cv`, and `confusion_matrix`.
- Produces: `python scripts/plot_results.py [--metrics PATH] [--out DIR]`, which writes `model-comparison.png` and `confusion-matrix.png`.

- [ ] **Step 1: Write the failing tests**

Write the complete file `tests/test_plot_results.py`:

```python
import json
import runpy
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "plot_results.py"


def test_writes_both_charts(tmp_path):
    scores = {"spam_f1": 0.9, "spam_precision": 0.95, "spam_recall": 0.85}
    metrics = tmp_path / "metrics.json"
    metrics.write_text(json.dumps({
        "best_model": "logistic_regression_ngrams",
        "cv": {"naive_bayes": scores, "logistic_regression_ngrams": scores},
        "confusion_matrix": {"tn": 90, "fp": 1, "fn": 2, "tp": 7},
    }), encoding="utf-8")

    main = runpy.run_path(str(SCRIPT))["main"]
    main(["--metrics", str(metrics), "--out", str(tmp_path / "images")])

    for name in ("model-comparison.png", "confusion-matrix.png"):
        assert (tmp_path / "images" / name).read_bytes().startswith(b"\x89PNG")
```

- [ ] **Step 2: Run them to verify they fail**

Run: `venv/Scripts/python.exe -m pytest tests/test_plot_results.py -v`
Expected: `FileNotFoundError` for `scripts/plot_results.py`.

- [ ] **Step 3: Implement**

Write the complete file `scripts/plot_results.py`:

```python
"""Draw the README charts from a training run's metrics.json."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).resolve().parents[1]

INK, MUTED, AXIS = "#191919", "#666666", "#c2c2c2"
SELECTED, BASELINE = "#257de0", "#c2c2c2"
SHARE_CMAP = LinearSegmentedColormap.from_list("share", ["#f4f9ff", "#cce3fd", "#257de0"])

MODEL_NAMES = {
    "naive_bayes": "Naive Bayes",
    "logistic_regression": "Logistic Regression",
    "logistic_regression_ngrams": "Logistic Regression + n-grams",
}
PANELS = {"spam_f1": "Spam F1", "spam_precision": "Precision", "spam_recall": "Recall"}


def plot_comparison(metrics: dict, path: Path) -> None:
    """One panel per score, one bar per model, with the selected model in blue."""
    models = list(metrics["cv"])
    colors = [SELECTED if m == metrics["best_model"] else BASELINE for m in models]
    fig, axes = plt.subplots(1, len(PANELS), figsize=(10, 2.6), sharey=True)
    for ax, (key, title) in zip(axes, PANELS.items()):
        values = [metrics["cv"][m][key] for m in models]
        ax.barh(range(len(models)), values, height=0.45, color=colors)
        for y, value in enumerate(values):
            ax.text(value + 0.02, y, f"{value:.3f}", va="center", color=INK, fontsize=10)
        ax.set_title(title, loc="left", color=INK, fontsize=11)
        ax.set_xlim(0, 1.2)
        ax.set_xticks([])
        ax.tick_params(axis="y", length=0, labelsize=10, labelcolor=INK)
        ax.spines[["top", "right", "bottom"]].set_visible(False)
        ax.spines["left"].set_color(AXIS)
    axes[0].set_yticks(range(len(models)), [MODEL_NAMES.get(m, m) for m in models])
    axes[0].invert_yaxis()
    fig.suptitle("5-fold cross-validation on the training split (selected model in blue)",
                 x=0.01, ha="left", color=MUTED, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)


def plot_confusion(metrics: dict, path: Path) -> None:
    """Counts per actual class, shaded by their share of that class."""
    cm = metrics["confusion_matrix"]
    counts = [[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]]
    shares = [[n / max(1, sum(row)) for n in row] for row in counts]
    fig, ax = plt.subplots(figsize=(4.6, 3.8))
    ax.pcolormesh(shares, cmap=SHARE_CMAP, vmin=0, vmax=1, edgecolors="white", linewidth=3)
    for y, row in enumerate(counts):
        for x, count in enumerate(row):
            color = "white" if shares[y][x] > 0.75 else INK
            ax.text(x + 0.5, y + 0.45, f"{count:,}", ha="center", va="center",
                    color=color, fontsize=18, fontweight="semibold")
            ax.text(x + 0.5, y + 0.68, f"{shares[y][x]:.1%} of actual {('ham', 'spam')[y]}",
                    ha="center", va="center", color=color, fontsize=9)
    ax.set_xticks([0.5, 1.5], ["Predicted ham", "Predicted spam"])
    ax.set_yticks([0.5, 1.5], ["Actual ham", "Actual spam"])
    ax.tick_params(length=0, labelsize=10, labelcolor=INK)
    ax.invert_yaxis()
    ax.spines[:].set_visible(False)
    ax.set_title("Held-out test messages", loc="left", color=MUTED, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", type=Path, default=ROOT / "models" / "metrics.json")
    parser.add_argument("--out", type=Path, default=ROOT / "docs" / "images")
    args = parser.parse_args(argv)

    metrics = json.loads(args.metrics.read_text(encoding="utf-8"))
    args.out.mkdir(parents=True, exist_ok=True)
    plot_comparison(metrics, args.out / "model-comparison.png")
    plot_confusion(metrics, args.out / "confusion-matrix.png")


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run the full suite**

Run: `venv/Scripts/python.exe -m pytest -q`
Expected: `72 passed`

- [ ] **Step 5: Commit**

```bash
git add tests/test_plot_results.py scripts/plot_results.py
git commit -m "feat: add script to chart training results" -m "Co-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>"
```

---

## Task 3: Build and smoke-test a Docker image

**Files:**
- Create: `Dockerfile`
- Create: `.dockerignore`
- Create: `scripts/smoke_test.py`

**Interfaces:**
- Consumes: `python -m spam_classifier.api`, `SPAM_HOST`, and `PORT` (Task 1).
- Produces: `python scripts/smoke_test.py IMAGE`, which exits non-zero on failure.

- [ ] **Step 1: Create the files**

Write the complete file `Dockerfile`:

```dockerfile
FROM python:3.12-slim AS base
WORKDIR /app
ENV PYTHONPATH=/app/src PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY src src

FROM base AS train
COPY data data
RUN python -m spam_classifier.cli train

FROM base AS runtime
RUN useradd --create-home --uid 1000 app
COPY --from=train /app/models models
ENV SPAM_HOST=0.0.0.0 PORT=8000
USER app
EXPOSE 8000
CMD ["python", "-m", "spam_classifier.api"]
```

Write the complete file `.dockerignore`:

```text
*
!requirements.txt
!src
!data
**/__pycache__
**/*.egg-info
```

Write the complete file `scripts/smoke_test.py`:

```python
"""Run a built image under the demo host's memory limit and check that it works."""

import json
import subprocess
import sys
import time
import urllib.request

SPAM = "WINNER!! Claim your free £1000 prize now, call 09061701461"
HAM = "Are we still meeting for lunch tomorrow?"


def docker(*args: str) -> str:
    return subprocess.run(
        ["docker", *args], check=True, stdout=subprocess.PIPE, text=True
    ).stdout.strip()


def request(url: str, body: dict | None = None):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=10) as response:
        return json.load(response)


def wait_until_healthy(base: str, timeout: float = 60) -> dict:
    deadline = time.monotonic() + timeout
    while True:
        try:
            return request(f"{base}/health")
        except OSError:
            if time.monotonic() > deadline:
                raise
            time.sleep(1)


def main(image: str) -> None:
    container = docker("run", "-d", "--memory=512m", "-p", "127.0.0.1::8000", image)
    try:
        base = "http://" + docker("port", container, "8000/tcp").splitlines()[0]
        health = wait_until_healthy(base)
        if not health["model_loaded"]:
            raise SystemExit("model is not loaded")

        results = request(f"{base}/predict", {"messages": [SPAM, HAM], "explain": True})
        if [r["label"] for r in results] != ["SPAM", "HAM"] or not results[0]["explanation"]:
            raise SystemExit(f"unexpected predictions: {results}")

        if docker("exec", container, "id", "-u") == "0":
            raise SystemExit("container runs as root")
        print("Smoke test passed:", docker("stats", "--no-stream", "--format",
                                            "{{.MemUsage}}", container))
    except BaseException:
        subprocess.run(["docker", "logs", container])
        raise
    finally:
        docker("rm", "-f", container)


if __name__ == "__main__":
    main(sys.argv[1])
```

- [ ] **Step 2: Build and check**

Run: `docker build -t spam-classifier . && venv/Scripts/python.exe scripts/smoke_test.py spam-classifier`
Expected: `Smoke test passed` with memory use well below 512 MiB (trial run: 108 MiB).

- [ ] **Step 3: Commit**

```bash
git add Dockerfile .dockerignore scripts/smoke_test.py
git commit -m "feat: add Docker image and smoke test" -m "Co-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>"
```

---

## Task 4: Add CI and the Render blueprint

**Files:**
- Create: `.github/workflows/ci.yml`
- Create: `render.yaml`

**Interfaces:**
- Consumes: `Dockerfile` and `scripts/smoke_test.py` (Task 3).
- Produces: workflow `CI` with jobs `test`, `model`, and `docker`.

- [ ] **Step 1: Create the files**

Write the complete file `.github/workflows/ci.yml`:

```yaml
name: CI

on:
  pull_request:
  push:
    branches: [main]

permissions:
  contents: read

jobs:
  test:
    runs-on: ubuntu-latest
    strategy:
      fail-fast: false
      matrix:
        python-version: ["3.10", "3.12"]
    steps:
      - uses: actions/checkout@v7
      - uses: actions/setup-python@v7
        with:
          python-version: ${{ matrix.python-version }}
          cache: pip
      - run: pip install -e ".[dev]"
      - run: pytest

  model:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v7
      - uses: actions/setup-python@v7
        with:
          python-version: "3.12"
          cache: pip
      - run: pip install -e .
      - run: spam-classify train
      - name: Check cross-validated spam F1
        run: |
          python - <<'PY'
          import json

          metrics = json.load(open("models/metrics.json"))
          f1 = metrics["cv"][metrics["best_model"]]["spam_f1"]
          print(f"{metrics['best_model']}: spam F1 = {f1}")
          if f1 < 0.94:
              raise SystemExit("Spam F1 is below 0.94")
          PY

  docker:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v7
      - run: docker build -t spam-classifier .
      - run: python3 scripts/smoke_test.py spam-classifier
```

Write the complete file `render.yaml`:

```yaml
services:
  - type: web
    name: spam-classifier
    runtime: docker
    plan: free
    branch: main
    autoDeployTrigger: checksPass
    healthCheckPath: /health
```

- [ ] **Step 2: Commit**

```bash
git add .github/workflows/ci.yml render.yaml
git commit -m "ci: test, check the model, and smoke-test the image" -m "Co-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>"
```

---

## Task 5: Update the README and verify

**Files:**
- Modify: `README.md`
- Create: `docs/images/web-ui.png`
- Create: `docs/images/model-comparison.png`
- Create: `docs/images/confusion-matrix.png`

**Interfaces:**
- Consumes: `scripts/plot_results.py` (Task 2) and `models/metrics.json` from a real training run.
- Produces: the finished README.

- [ ] **Step 1: Generate the images**

Run `venv/Scripts/python.exe scripts/plot_results.py`. Then start the server and save a
screenshot of a single and a batch classification, with one "Why?" row open, as
`docs/images/web-ui.png`.

- [ ] **Step 2: Update the README**

In `README.md`, replace:

````markdown
# Email / SMS Spam Classifier (Machine Learning)
````

with:

````markdown
# Email / SMS Spam Classifier (Machine Learning)

[![CI](https://github.com/manh3001/email-spam-classifier-ml/actions/workflows/ci.yml/badge.svg)](https://github.com/manh3001/email-spam-classifier-ml/actions/workflows/ci.yml)
````

In `README.md`, replace:

````markdown
the best model by cross-validated spam F1 together with its decision threshold.
````

with:

````markdown
the best model by cross-validated spam F1 together with its decision threshold.

![Web UI highlighting the words behind each prediction](docs/images/web-ui.png)

## Results

| Model (5-fold cross-validation) | Spam F1 | Precision | Recall |
|---|---|---|---|
| Naive Bayes | 0.772 | 1.000 | 0.628 |
| Logistic Regression | 0.886 | 0.903 | 0.870 |
| **Logistic Regression + n-grams (selected)** | 0.963 | 0.980 | 0.948 |

![Cross-validated scores by model](docs/images/model-comparison.png)

On 1,029 held-out messages, the selected model reaches a spam F1 of **0.960**
(precision 0.976, recall 0.945): it flags 3 legitimate messages and misses 7
spam messages.

<img src="docs/images/confusion-matrix.png" alt="Confusion matrix on held-out messages" width="420">

431 duplicate messages were removed before splitting, so none appear in both training and
test data. After retraining, update the charts with `python scripts/plot_results.py`
and the figures above from `models/metrics.json`.

### Limitations

- The model has only seen English SMS messages. These results do not carry over to
  other languages or to full emails.
- The dataset is old, so newer kinds of spam may be missed.
- Word highlighting shows what influenced this model, not proof that a message is spam.

## Quick start with Docker

```bash
docker build -t spam-classifier .
docker run --rm -p 8000:8000 spam-classifier
```

Then open http://127.0.0.1:8000. The model is trained while the image is built.
````

In `README.md`, replace:

````markdown
models/                # saved model + metrics (created by training; gitignored)
````

with:

````markdown
models/                # saved model + metrics (created by training; gitignored)
scripts/               # result charts and Docker smoke test
````

In `README.md`, replace:

````markdown
spam-serve            # serves http://127.0.0.1:8000
```
````

with:

````markdown
spam-serve            # serves http://127.0.0.1:8000
```

Set `SPAM_HOST` and `PORT` to change the address.
````

In `README.md`, delete:

````markdown
 If the page looks outdated after an upgrade, hard-refresh it (Ctrl+F5).
````

In `README.md`, replace:

````markdown
is `null` if the deployed model is one of the baselines.
````

with:

````markdown
is `null` if the deployed model is one of the baselines.

A request may contain up to 100 messages of 5,000 characters each; larger ones get a
422 response.

## Deployment

`render.yaml` describes a free [Render](https://render.com) web service:

1. In the Render dashboard, choose **New > Blueprint** and connect this repository.
2. Review the `spam-classifier` service and apply the blueprint.

Render then deploys each commit on `main` once its CI checks pass. Free services sleep
after 15 minutes without traffic, so the first visit can take about a minute.
````

In `README.md`, replace:

````markdown
```bash
pytest
```
````

with:

````markdown
```bash
pytest
python scripts/smoke_test.py spam-classifier   # checks a built Docker image
```

CI runs the tests on Python 3.10 and 3.12, trains the real model and requires a
cross-validated spam F1 of at least 0.94, and smoke-tests the Docker image.
````

- [ ] **Step 3: Check the page in a browser**

The privacy note is visible, and classifying 101 lines shows "Send up to 100 messages
of 5,000 characters each."

- [ ] **Step 4: Commit**

```bash
git add README.md docs/images/web-ui.png docs/images/model-comparison.png docs/images/confusion-matrix.png
git commit -m "docs: add results, Docker, and deployment to the README" -m "Co-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>"
```

- [ ] **Step 5: Push, open the pull request, and confirm all CI jobs pass**
