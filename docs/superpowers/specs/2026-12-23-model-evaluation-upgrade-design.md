# Model and Evaluation Upgrade - Design

Date: 2026-12-23
Status: Awaiting user review

## Context

The project is a portfolio piece. It is being upgraded in three phases, each
with its own spec and PR:

1. **Model and evaluation (this spec)**
2. Keyword explanations in the web UI
3. CI, Docker, and a README with results and charts

## Problems

- `tests/test_cli.py` trains without `--metrics`, so every `pytest` run
  overwrites the real `models/metrics.json` with toy-data scores (F1 = 1.0),
  which the web UI then displays.
- The dataset has 5572 rows, 431 of them duplicates after cleaning. With the
  default split, 131 of 1115 test rows also appear in the training set.
- The model is selected on the same test set used to report its score.
- `clean_text` removes punctuation and symbols that carry spam signal.
- The spam threshold is hard-coded to 0.5.

## Evidence

Exploratory 5-fold cross-validation on the whole deduplicated dataset, at the
default threshold:

| Model | Spam F1 | Precision | Recall |
|---|---|---|---|
| Naive Bayes (current) | 0.795 | 1.000 | 0.661 |
| Logistic Regression (current) | 0.895 | 0.905 | 0.886 |
| Logistic Regression, word + char n-grams | 0.963 | 0.984 | 0.942 |
| LinearSVC, word + char n-grams | 0.962 | 0.993 | 0.933 |

Logistic Regression is preferred over LinearSVC: the F1 is equivalent, it
provides probabilities without extra calibration, and its coefficients support
the explanations planned for phase 2.

## Goals

- Report scores free of duplicate leakage and test-set selection.
- Ship the stronger model with a threshold that favors high precision.
- Keep the CLI commands, API response shapes, and web UI working.

## Non-goals

Transformer models, Vietnamese support, email parsing, UI changes, CI, Docker.

## Design

### Data (`data.py`)

`load_dataset` stays a plain loader. A new `deduplicate(df)` keeps the first row
for each `clean_text(message)` value and returns the original message text. If
duplicates carry conflicting labels, it logs a warning with the count and still
keeps the first row. `train` calls it before splitting.

### Pipelines (`model.py`)

Every pipeline accepts raw text and owns its preprocessing, so callers no longer
call `clean_text` themselves.

- `naive_bayes`, `logistic_regression`: unchanged baselines, with
  `TfidfVectorizer(preprocessor=clean_text, stop_words="english")`.
- `logistic_regression_ngrams`: a `FeatureUnion` of word (1,2) and `char_wb`
  (2,5) TF-IDF vectorizers, both with `sublinear_tf=True` and default
  lowercasing, then `LogisticRegression(C=10, class_weight="balanced",
  max_iter=2000, random_state=RANDOM_STATE)`.

All pipelines keep the step names `tfidf` and `clf`.

### Training (`train.py`)

1. Load, deduplicate, and make a stratified train/test split.
2. For each candidate, get out-of-fold spam probabilities on the training split
   with 5-fold stratified, shuffled, seeded cross-validation.
3. Select the candidate with the highest pooled out-of-fold spam F1 at 0.5.
4. Choose the threshold for that candidate from the same probabilities.
5. Fit it on the full training split and evaluate once on the test split at the
   chosen threshold.
6. Save that fitted model and its metrics. It is not refitted on the test data,
   so the reported scores describe the saved artifact.

If either class has fewer than 5 training rows, `train` raises a `ValueError`
that states the requirement.

### Threshold

Among thresholds with out-of-fold precision >= 0.98 (`MIN_PRECISION` in
`config.py`), choose the one with the highest recall; break ties with the higher
threshold. If none qualifies, choose the threshold with the highest F1. The
precision target is met on training folds and is not guaranteed on new data.

This is a pure function of labels and probabilities, tested separately. A
message is spam when its unrounded probability is >= the threshold.

### Artifact (`predict.py`)

The joblib file holds a dictionary: `format_version` (1), `model_name`,
`pipeline`, and `threshold`. `SpamClassifier(pipeline, threshold=0.5)` remains
constructible directly.

Loading a file in any other format, including existing bare pipelines, raises
`ModelFormatError` with an instruction to retrain. The CLI prints the error and
exits with code 1. The API starts with no model loaded, logs the reason, and
returns its existing 503 response from `/predict`.

### Metrics

`metrics.json` keeps `best_model`, `accuracy`, `spam_f1`, `spam_precision`, and
`spam_recall`, all measured on the test split at the chosen threshold. It adds:

- `threshold`
- `confusion_matrix`: `{tn, fp, fn, tp}` on the test split
- `cv`: per candidate, pooled out-of-fold spam F1, precision, and recall at 0.5
- `dataset`: rows loaded, duplicates removed, train size, and test size

### CLI (`cli.py`)

When `--metrics` is omitted, metrics are written as `metrics.json` beside the
`--model` file. The default location is unchanged, and training to a custom model
path can no longer overwrite the real metrics.

## Testing

- Deduplication: normalized duplicates, original text kept, label conflicts.
- Threshold: precision constraint, recall maximized, ties, F1 fallback.
- Training: metrics fields, artifact contents, too-few-rows error.
- Prediction: custom threshold honored, raw text accepted, old format rejected.
- CLI: metrics written beside a custom model path; old-format model exits 1.
- API: an old-format model gives `model_loaded: false` and 503.
- Existing CSV fixtures repeat two identical rows, so they need distinct
  messages to survive deduplication.

## Acceptance criteria

- The full test suite passes and leaves `models/` unchanged.
- `spam-classify train` on the real dataset selects by cross-validation and
  writes the new metrics.
- The selected model's cross-validated spam F1 is at least 0.94.
- Single and batch classification work through the CLI, API, and web UI.
- The README describes the new training and evaluation process.
