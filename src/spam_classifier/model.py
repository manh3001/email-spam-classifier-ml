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
