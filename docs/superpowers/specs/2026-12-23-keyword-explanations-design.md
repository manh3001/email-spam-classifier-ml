# Keyword Explanations - Design

Date: 2026-12-23
Status: Awaiting user review

## Context

Phase 2 of the portfolio upgrade. It builds on the n-gram model from
`2026-12-23-model-evaluation-upgrade-design.md` (PR #5). Phase 3 covers CI,
Docker, and the README results.

The web UI shows a label and probability but not why. The model's features
include character fragments such as `fre` or `!!`, which are unreadable when
listed directly, so explanations are shown per word of the message.

## Goals

- Highlight the words that push a message toward spam or ham.
- Reflect the model's real calculation, not an approximation of it.
- Leave existing API callers unaffected.

## Non-goals

CLI explanations, explanations for the baseline models, a "report a mistake"
button, and any change to the model or threshold.

## Design

### Attribution (`explain.py`)

`explain_words(pipeline, text) -> list[dict] | None` returns one
`{"word": str, "score": float}` per whitespace-separated word, in message order.
Words keep their original case and punctuation.

The model's log-odds are the intercept plus, for each feature, its coefficient
times its TF-IDF value. Each feature's contribution is divided equally among its
occurrences in the message, then assigned:

- character n-gram or single word: to the word containing it
- word pair: half to each of its two words (all of it if both are in one word)

Therefore, before rounding, the word scores plus the intercept equal the model's
log-odds. A prototype confirmed this on all 5572 dataset messages, with a maximum
error of about 3e-14 and about 2 ms per message.

Positive scores push toward spam and negative scores toward ham. Scores are
log-odds contributions, not probabilities. The function returns unrounded scores.

Occurrences are found with the fitted vectorizers' own analyzer and tokenizer, so
they cannot drift from the model's settings. The function returns `None` unless
the `tfidf` step is a `FeatureUnion` with `word` and `char` vectorizers and the
classifier is a `LogisticRegression`. Empty text returns an empty list.

`SpamClassifier.explain(text)` delegates to this function. `predict` and
`predict_batch` are unchanged.

### API (`api.py`)

`POST /predict` accepts an optional `explain` boolean, default `false`.

- `false`: the response is exactly as it is today.
- `true`: each result adds `explanation`, the list of words with scores rounded
  to 4 decimals, or `null` if the model is unsupported.

```json
[{"text": "Free prize", "label": "SPAM", "spam_probability": 0.97,
  "explanation": [{"word": "Free", "score": 2.05}, {"word": "prize", "score": 1.63}]}]
```

The scores above are illustrative.

### Web UI (`web/`)

The page always requests explanations.

- **Single message:** the message appears below the result with its words
  highlighted, followed by a legend.
- **Batch:** each row has a "Why?" button that shows or hides the highlighted
  message in a row beneath it. It is a real button with `aria-expanded`, so it
  works from the keyboard.
- **Color:** red for spam, green for ham. Opacity is proportional to
  `|score| / max(1, largest |score| in the message)`; the floor of 1 keeps weak
  evidence from looking strong. Words with `|score| < 0.1` are not highlighted.
- **Without color:** spam words are also underlined. Hovering over any word shows
  its signed score.
- **Unsupported model:** `explanation` is `null`; no highlight, legend, or "Why?"
  button is shown.

Words are joined with single spaces, so original line breaks are not preserved
in the highlighted view. All message text passes through the existing `esc`
helper.

## Testing

- Attribution: scores plus intercept equal `decision_function` for ordinary,
  repeated-word, symbol-only, unseen-word, mixed-whitespace, and accented text.
- Attribution: word order and original text kept; empty text gives `[]`;
  baseline pipelines give `None`.
- API: no `explanation` key by default; present and ordered when requested;
  `null` for an unsupported model.
- Web UI, checked in a headless browser because the project has no JavaScript
  test setup: single and batch highlighting, the "Why?" toggle, the unsupported
  case, and a message containing HTML displayed as text.

## Acceptance criteria

- The full test suite passes and adds no dependencies.
- Word scores match the real model's log-odds within 1e-9 on every dataset
  message.
- The browser checks above pass against the real model.
- The README describes the highlighting and the `explain` option.
