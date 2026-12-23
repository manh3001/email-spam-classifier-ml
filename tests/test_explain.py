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
