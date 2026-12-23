# Keyword Explanations Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Show which words push a message toward spam or ham, using the model's exact calculation.

**Architecture:** `explain.py` divides each n-gram feature's log-odds contribution among the words that produced it. The API returns these scores on request, and the web UI renders them as highlighted words.

**Tech Stack:** Python, scikit-learn 1.5.1, FastAPI, vanilla JavaScript and CSS, pytest.

**Spec:** `docs/superpowers/specs/2026-12-23-keyword-explanations-design.md`

## Global Constraints

- Add no dependencies. Do not change the model, threshold, or training.
- Without `explain`, the `/predict` response stays exactly as it is.
- All message text rendered in the page passes through `esc`.
- Run commands from the repo root in Git Bash, on branch `feature/keyword-explanations`.

---

## Task 1: Attribute model scores to words

**Files:**
- Create: `tests/test_explain.py`
- Create: `src/spam_classifier/explain.py`
- Modify: `src/spam_classifier/predict.py`

**Interfaces:**
- Consumes: `build_pipelines()["logistic_regression_ngrams"]`, whose `tfidf` step is a `FeatureUnion` of `word` and `char` vectorizers.
- Produces: `explain_words(pipeline, text: str) -> list[dict] | None` in `explain.py`; `SpamClassifier.explain(text: str) -> list[dict] | None`. Each dict is `{"word": str, "score": float}`, unrounded.

- [ ] **Step 1: Write the failing tests**

Write the complete file `tests/test_explain.py`:

```python
import pytest

from spam_classifier.explain import explain_words
from spam_classifier.model import build_pipelines
from spam_classifier.predict import SpamClassifier

MESSAGES = [
    "WIN free money now, click here!!!",
    "free cash prize claim now £100",
    "winner! free voucher, click",
    "are we still meeting tomorrow?",
    "see you in class later",
    "thanks for the lift home",
]


def _fitted_pipeline(name="logistic_regression_ngrams"):
    return build_pipelines()[name].fit(MESSAGES, [1, 1, 1, 0, 0, 0])


@pytest.mark.parametrize("text", [
    "Free money, click now",
    "free free FREE free",
    "!!! £££ ?",
    "zzzz qqqq",
    "  free\n\tcash   prize ",
    "free-cash prize",
    "Chúc mừng bạn đã trúng thưởng",
])
def test_scores_plus_intercept_equal_model_log_odds(text):
    pipe = _fitted_pipeline()
    total = sum(w["score"] for w in explain_words(pipe, text))
    expected = pipe.decision_function([text])[0]
    assert total + pipe.named_steps["clf"].intercept_[0] == pytest.approx(expected, abs=1e-9)


def test_keeps_original_words_in_order():
    words = explain_words(_fitted_pipeline(), "FREE  cash!!!\nsee you")
    assert [w["word"] for w in words] == ["FREE", "cash!!!", "see", "you"]


def test_score_sign_matches_direction():
    free, tomorrow = explain_words(_fitted_pipeline(), "free tomorrow")
    assert free["score"] > 0 > tomorrow["score"]


def test_empty_text_has_no_words():
    assert explain_words(_fitted_pipeline(), "  ") == []


@pytest.mark.parametrize("name", ["naive_bayes", "logistic_regression"])
def test_unsupported_models_return_none(name):
    assert explain_words(_fitted_pipeline(name), "free cash") is None


def test_classifier_delegates_to_explain_words():
    pipe = _fitted_pipeline()
    assert SpamClassifier(pipe).explain("free cash") == explain_words(pipe, "free cash")
```

- [ ] **Step 2: Run them to verify they fail**

Run: `venv/Scripts/python.exe -m pytest tests/test_explain.py -v`
Expected: collection error, `No module named 'spam_classifier.explain'`.

- [ ] **Step 3: Implement**

Write the complete file `src/spam_classifier/explain.py`:

```python
"""Explain a prediction by attributing the model's score to each word."""

from collections import Counter

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion


def _vectorizers(pipeline):
    """Return the (word, char) vectorizers, or None if the model is unsupported."""
    tfidf = pipeline.named_steps["tfidf"]
    if not isinstance(tfidf, FeatureUnion):
        return None
    if not isinstance(pipeline.named_steps["clf"], LogisticRegression):
        return None
    if [name for name, _ in tfidf.transformer_list] != ["word", "char"]:
        return None
    return tuple(vectorizer for _, vectorizer in tfidf.transformer_list)


def _occurrences(words, word_vec, char_vec) -> list[tuple[int, tuple[int, ...]]]:
    """List every known feature occurrence as (feature index, word positions)."""
    # FeatureUnion places the char features after all the word features.
    offset = len(word_vec.vocabulary_)
    char_ngrams = char_vec.build_analyzer()
    tokenize = word_vec.build_tokenizer()

    found, tokens = [], []
    for i, word in enumerate(words):
        # char_wb n-grams never cross whitespace, so each word stands alone.
        for gram in char_ngrams(word):
            if gram in char_vec.vocabulary_:
                found.append((offset + char_vec.vocabulary_[gram], (i,)))
        tokens.extend((token, i) for token in tokenize(word.lower()))

    for token, i in tokens:
        if token in word_vec.vocabulary_:
            found.append((word_vec.vocabulary_[token], (i,)))
    for (first, i), (second, j) in zip(tokens, tokens[1:]):
        pair = f"{first} {second}"
        if pair in word_vec.vocabulary_:
            found.append((word_vec.vocabulary_[pair], (i, j)))
    return found


def explain_words(pipeline, text: str) -> list[dict] | None:
    """Score each word's push toward spam (positive) or ham (negative).

    Scores plus the model intercept equal the model's log-odds. Returns None
    when the pipeline is not the word + character n-gram logistic regression.
    """
    vectorizers = _vectorizers(pipeline)
    if vectorizers is None:
        return None

    row = pipeline.named_steps["tfidf"].transform([text]).tocsr()
    coef = pipeline.named_steps["clf"].coef_[0]
    contribution = dict(zip(row.indices, row.data * coef[row.indices]))

    words = text.split()
    occurrences = _occurrences(words, *vectorizers)
    counts = Counter(feature for feature, _ in occurrences)
    scores = [0.0] * len(words)
    for feature, positions in occurrences:
        share = contribution[feature] / counts[feature] / len(positions)
        for i in positions:
            scores[i] += float(share)
    return [{"word": word, "score": score} for word, score in zip(words, scores)]
```

In `src/spam_classifier/predict.py`, replace:

```python
from .config import MODEL_PATH
```

with:

```python
from .config import MODEL_PATH
from .explain import explain_words
```

In `src/spam_classifier/predict.py`, replace:

```python
    def predict_batch(self, texts: list[str]) -> list[dict]:
        return [self.predict(t) for t in texts]
```

with:

```python
    def predict_batch(self, texts: list[str]) -> list[dict]:
        return [self.predict(t) for t in texts]

    def explain(self, text: str) -> list[dict] | None:
        """Return per-word scores, or None if the model cannot be explained."""
        return explain_words(self.pipeline, text)
```

- [ ] **Step 4: Run the full suite**

Run: `venv/Scripts/python.exe -m pytest -q`
Expected: `63 passed`

- [ ] **Step 5: Commit**

```bash
git add tests/test_explain.py src/spam_classifier/explain.py src/spam_classifier/predict.py
git commit -m "feat: attribute model scores to words" -m "Co-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>"
```

---

## Task 2: Return explanations from the API on request

**Files:**
- Modify: `tests/test_api.py`
- Modify: `src/spam_classifier/api.py`

**Interfaces:**
- Consumes: `SpamClassifier.explain(text) -> list[dict] | None` (Task 1).
- Produces: `POST /predict` accepts `explain: bool = false`. When true, each result has `explanation`: a list of `{"word", "score"}` rounded to 4 decimals, or `null`.

- [ ] **Step 1: Write the failing tests**

In `tests/test_api.py`, replace:

```python
def _fitted_classifier():
    pipe = build_pipelines()["logistic_regression"]
```

with:

```python
def _fitted_classifier(name="logistic_regression"):
    pipe = build_pipelines()[name]
```

In `tests/test_api.py`, replace:

```python
def test_predict_empty_is_400(
```

with:

```python
def test_predict_omits_explanation_by_default():
    client = TestClient(create_app(classifier=_fitted_classifier("logistic_regression_ngrams")))
    [result] = client.post("/predict", json={"messages": ["free prize"]}).json()
    assert set(result) == {"text", "label", "spam_probability"}


def test_predict_returns_explanation_on_request():
    client = TestClient(create_app(classifier=_fitted_classifier("logistic_regression_ngrams")))
    r = client.post("/predict", json={"messages": ["FREE prize!", "see you"], "explain": True})
    first, second = r.json()
    assert [w["word"] for w in first["explanation"]] == ["FREE", "prize!"]
    assert [w["word"] for w in second["explanation"]] == ["see", "you"]
    score = first["explanation"][0]["score"]
    assert score > 0 and score == round(score, 4)


def test_predict_explanation_is_null_for_unsupported_model():
    client = TestClient(create_app(classifier=_fitted_classifier("logistic_regression")))
    [result] = client.post("/predict", json={"messages": ["free prize"], "explain": True}).json()
    assert result["explanation"] is None


def test_predict_empty_is_400(
```

- [ ] **Step 2: Run them to verify they fail**

Run: `venv/Scripts/python.exe -m pytest tests/test_api.py -v`
Expected: the two tests that request an explanation fail with `KeyError: 'explanation'`.

- [ ] **Step 3: Implement**

In `src/spam_classifier/api.py`, replace:

```python
    messages: list[str]
```

with:

```python
    messages: list[str]
    explain: bool = False
```

In `src/spam_classifier/api.py`, replace:

```python
def _load_classifier(model_path):
```

with:

```python
def _explanation(classifier, text: str) -> list[dict] | None:
    words = classifier.explain(text)
    if words is None:
        return None
    return [{"word": w["word"], "score": round(w["score"], 4)} for w in words]


def _load_classifier(model_path):
```

In `src/spam_classifier/api.py`, replace:

```python
        results = app.state.classifier.predict_batch(texts)
        return [{"text": t, **r} for t, r in zip(texts, results)]
```

with:

```python
        classifier = app.state.classifier
        results = [{"text": t, **r} for t, r in zip(texts, classifier.predict_batch(texts))]
        if req.explain:
            for result in results:
                result["explanation"] = _explanation(classifier, result["text"])
        return results
```

- [ ] **Step 4: Run the full suite**

Run: `venv/Scripts/python.exe -m pytest -q`
Expected: `66 passed`

- [ ] **Step 5: Commit**

```bash
git add tests/test_api.py src/spam_classifier/api.py
git commit -m "feat: return word explanations from the predict API" -m "Co-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>"
```

---

## Task 3: Highlight words in the web UI

**Files:**
- Modify: `src/spam_classifier/web/app.js`
- Modify: `src/spam_classifier/web/style.css`

**Interfaces:**
- Consumes: `explanation` from `POST /predict` (Task 2).
- Produces: `explanationHTML(explanation) -> string`, empty when unsupported.

- [ ] **Step 1: Implement**

In `src/spam_classifier/web/app.js`, replace:

```javascript
    body: JSON.stringify({ messages }),
```

with:

```javascript
    body: JSON.stringify({ messages, explain: true }),
```

In `src/spam_classifier/web/app.js`, replace:

```javascript
async function postPredict(
```

with:

```javascript
// Highlight each word by its push toward spam or ham. Empty when unsupported.
function explanationHTML(explanation) {
  if (!explanation || explanation.length === 0) return "";
  // The floor of 1 keeps weak evidence from looking strong.
  const peak = explanation.reduce((max, w) => Math.max(max, Math.abs(w.score)), 1);
  const words = explanation.map(({ word, score }) => {
    const title = `${score > 0 ? "+" : ""}${score.toFixed(2)}`;
    if (Math.abs(score) < 0.1) return `<span title="${title}">${esc(word)}</span>`;
    const cls = score > 0 ? "word-spam" : "word-ham";
    const strength = (Math.abs(score) / peak).toFixed(2);
    return `<span class="word ${cls}" style="--strength:${strength}" title="${title}">${esc(word)}</span>`;
  }).join(" ");
  return `<p class="explanation">${words}</p>
          <p class="legend"><span class="word word-spam" style="--strength:1">pushes toward spam</span>
            <span class="word word-ham" style="--strength:1">pushes toward ham</span>
            Stronger color means more influence.</p>`;
}

async function postPredict(
```

In `src/spam_classifier/web/app.js`, replace:

```javascript
      `<div class="result-card">${labelTag(r.label)} ${barHTML(r.spam_probability)}</div>`;
```

with:

```javascript
      `<div class="result-card">${labelTag(r.label)} ${barHTML(r.spam_probability)}${explanationHTML(r.explanation)}</div>`;
```

In `src/spam_classifier/web/app.js`, replace:

```javascript
    tbody.innerHTML = results.map((r) =>
      `<tr><td>${esc(r.text)}</td><td>${labelTag(r.label)}</td><td>${barHTML(r.spam_probability)}</td></tr>`
    ).join("");
```

with:

```javascript
    tbody.innerHTML = results.map((r, i) => {
      const why = explanationHTML(r.explanation);
      const button = why && `<button class="why-btn" aria-expanded="false" aria-controls="why-${i}">Why?</button>`;
      const row = `<tr><td>${esc(r.text)}</td><td>${labelTag(r.label)} ${button}</td><td>${barHTML(r.spam_probability)}</td></tr>`;
      return why ? `${row}<tr id="why-${i}" class="hidden"><td colspan="3">${why}</td></tr>` : row;
    }).join("");
```

In `src/spam_classifier/web/app.js`, replace:

```javascript
loadMetrics();
```

with:

```javascript
$("batch-result").addEventListener("click", (e) => {
  const button = e.target.closest(".why-btn");
  if (!button) return;
  const hidden = $(button.getAttribute("aria-controls")).classList.toggle("hidden");
  button.setAttribute("aria-expanded", String(!hidden));
});

loadMetrics();
```

Append to `src/spam_classifier/web/style.css`:

```css
.explanation { line-height: 1.9; overflow-wrap: anywhere; }
.legend { font-size: .8rem; }
.word { padding: .1rem .25rem; border-radius: 4px; }
.word-spam { background: rgb(217 48 68 / calc(var(--strength) * .55)); text-decoration: underline; }
.word-ham { background: rgb(30 150 80 / calc(var(--strength) * .55)); }
.why-btn { padding: .15rem .5rem; font-size: .8rem; }
```

- [ ] **Step 2: Verify in a browser**

Run `venv/Scripts/spam-serve.exe` with a trained model, then open
http://127.0.0.1:8000 in a clean profile or hard-refresh, because browsers may
cache the old `app.js`. Check that:

- a single message shows highlighted words and a legend
- each batch row's "Why?" button opens and closes its explanation and updates `aria-expanded`
- `<img src=x onerror=alert(1)>` is displayed as text in both views
- with a baseline model, there is no highlight, legend, or "Why?" button

- [ ] **Step 3: Commit**

```bash
git add src/spam_classifier/web/app.js src/spam_classifier/web/style.css
git commit -m "feat: highlight influential words in the web UI" -m "Co-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>"
```

---

## Task 4: Document and verify

**Files:**
- Modify: `README.md`

**Interfaces:**
- Consumes: everything above.
- Produces: updated documentation.

- [ ] **Step 1: Update the README**

In `README.md`, replace:

````markdown
Open the URL in a browser to classify single or batch messages, see a spam-confidence bar, and view the deployed model's metrics. The JSON API is also usable directly:
````

with:

````markdown
Open the URL in a browser to classify single or batch messages, see a spam-confidence bar, and view the deployed model's metrics. Words that push a message toward spam or ham are highlighted; use the "Why?" button to show them for a batch row. If the page looks outdated after an upgrade, hard-refresh it (Ctrl+F5).

The JSON API is also usable directly:
````

In `README.md`, replace:

````markdown
  -d '{"messages": ["Free prize, click now!", "see you tomorrow"]}'
```
````

with:

````markdown
  -d '{"messages": ["Free prize, click now!", "see you tomorrow"]}'
```

Add `"explain": true` to include an `explanation` for each message: a list of
`{"word", "score"}`, where positive scores push toward spam and negative ones toward
ham. Scores are contributions to the model's log-odds, not probabilities. The value
is `null` if the deployed model is one of the baselines.
````

In `README.md`, replace:

````markdown
7. `predict.SpamClassifier` loads the model with its threshold and classifies messages.
````

with:

````markdown
7. `predict.SpamClassifier` loads the model with its threshold and classifies messages.
8. `explain.explain_words` divides the n-gram model's score among the words of a message.
````

- [ ] **Step 2: Check attribution against the real model**

```bash
venv/Scripts/python.exe - <<'PY'
from spam_classifier.data import load_dataset
from spam_classifier.predict import SpamClassifier

clf = SpamClassifier.load()
intercept = clf.pipeline.named_steps["clf"].intercept_[0]
messages = load_dataset()["message"].tolist()
log_odds = clf.pipeline.decision_function(messages)
print(max(abs(sum(w["score"] for w in clf.explain(m)) + intercept - x)
          for m, x in zip(messages, log_odds)))
PY
```

Expected: a value below 1e-9.

- [ ] **Step 3: Run the full suite**

Run: `venv/Scripts/python.exe -m pytest -q`
Expected: `66 passed`

- [ ] **Step 4: Commit**

```bash
git add README.md
git commit -m "docs: describe word explanations" -m "Co-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>"
```
