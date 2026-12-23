# Email / SMS Spam Classifier (Machine Learning)

Classifies SMS messages as **spam** or **ham** using TF-IDF features and
scikit-learn. Compares two baselines (Multinomial Naive Bayes and Logistic
Regression) with a word + character n-gram Logistic Regression, then persists
the best model by cross-validated spam F1 together with its decision threshold.

## Project layout

```text
src/spam_classifier/   # package: data, preprocessing, model, train, predict, cli
tests/                 # pytest suite
data/spam.csv          # dataset (UCI SMS Spam Collection format)
models/                # saved model + metrics (created by training; gitignored)
```

## Setup

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -e ".[dev]"         # installs the package + dev tools
```

## Usage

Train (writes `models/spam_pipeline.joblib` and `models/metrics.json`):

```bash
spam-classify train
```

Metrics are written beside the model, so `--model path/to/model.joblib` also
writes `path/to/metrics.json` unless `--metrics` is given. Models saved before the
versioned format must be retrained.

Predict a single message:

```bash
spam-classify predict "Congratulations! You won a free iPhone, click now"
```

Predict a file of messages (one per line):

```bash
spam-classify predict --file test_messages.txt
```

## Web UI

Start the API + web page (requires a trained model — run `spam-classify train` first):

```bash
spam-serve            # serves http://127.0.0.1:8000
```

Open the URL in a browser to classify single or batch messages, see a spam-confidence bar, and view the deployed model's metrics. Words that push a message toward spam or ham are highlighted; use the "Why?" button to show them for a batch row. If the page looks outdated after an upgrade, hard-refresh it (Ctrl+F5).

The JSON API is also usable directly:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"messages": ["Free prize, click now!", "see you tomorrow"]}'
```

Add `"explain": true` to include an `explanation` for each message: a list of
`{"word", "score"}`, where positive scores push toward spam and negative ones toward
ham. Scores are contributions to the model's log-odds, not probabilities. The value
is `null` if the deployed model is one of the baselines.

## Testing

```bash
pytest
```

## How it works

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
8. `explain.explain_words` divides the n-gram model's score among the words of a message.

Actual metrics are written to `models/metrics.json` after each training run.
