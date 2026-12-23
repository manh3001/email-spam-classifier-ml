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
