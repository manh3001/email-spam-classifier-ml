# Email / SMS Spam Classifier (Machine Learning)

[![CI](https://github.com/manh3001/email-spam-classifier-ml/actions/workflows/ci.yml/badge.svg)](https://github.com/manh3001/email-spam-classifier-ml/actions/workflows/ci.yml)

Classifies SMS messages as **spam** or **ham** using TF-IDF features and
scikit-learn. Compares two baselines (Multinomial Naive Bayes and Logistic
Regression) with a word + character n-gram Logistic Regression, then persists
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

## Project layout

```text
src/spam_classifier/   # package: data, preprocessing, model, train, predict, cli
tests/                 # pytest suite
data/spam.csv          # dataset (UCI SMS Spam Collection format)
models/                # saved model + metrics (created by training; gitignored)
scripts/               # result charts and Docker smoke test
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

Set `SPAM_HOST` and `PORT` to change the address.

Open the URL in a browser to classify single or batch messages, see a spam-confidence bar, and view the deployed model's metrics. Words that push a message toward spam or ham are highlighted; use the "Why?" button to show them for a batch row.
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

A request may contain up to 100 messages of 5,000 characters each; larger ones get a
422 response.

## Deployment

`render.yaml` describes a free [Render](https://render.com) web service:

1. In the Render dashboard, choose **New > Blueprint** and connect this repository.
2. Review the `spam-classifier` service and apply the blueprint.

Render then deploys each commit on `main` once its CI checks pass. Free services sleep
after 15 minutes without traffic, so the first visit can take about a minute.

## Testing

```bash
pytest
python scripts/smoke_test.py spam-classifier   # checks a built Docker image
```

CI runs the tests on Python 3.10 and 3.12, trains the real model and requires a
cross-validated spam F1 of at least 0.94, and smoke-tests the Docker image.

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
