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
