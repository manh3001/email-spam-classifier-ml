import json

import pytest

from spam_classifier.model import build_pipelines
from spam_classifier.predict import SpamClassifier
from spam_classifier.train import train


def _train(csv, out_dir):
    return train(
        data_path=csv,
        model_path=out_dir / "pipe.joblib",
        metrics_path=out_dir / "metrics.json",
        test_size=0.4,
        random_state=0,
    )


def test_train_writes_artifacts_and_returns_summary(tmp_path, learnable_csv):
    out_dir = tmp_path / "models"
    summary = _train(learnable_csv, out_dir)

    assert (out_dir / "pipe.joblib").exists()
    assert json.loads((out_dir / "metrics.json").read_text()) == summary
    for key in ("accuracy", "spam_f1", "spam_precision", "spam_recall"):
        assert 0.0 <= summary[key] <= 1.0


def test_summary_describes_selection_and_evaluation(tmp_path, learnable_csv):
    summary = _train(learnable_csv, tmp_path)

    assert set(summary["cv"]) == set(build_pipelines())
    best_f1 = max(scores["spam_f1"] for scores in summary["cv"].values())
    assert summary["cv"][summary["best_model"]]["spam_f1"] == best_f1

    assert summary["dataset"] == {
        "rows_loaded": 30, "duplicates_removed": 0, "train_size": 18, "test_size": 12,
    }
    assert set(summary["confusion_matrix"]) == {"tn", "fp", "fn", "tp"}
    assert sum(summary["confusion_matrix"].values()) == 12

    clf = SpamClassifier.load(tmp_path / "pipe.joblib")
    assert summary["threshold"] == round(clf.threshold, 4)


def test_duplicates_are_removed_before_splitting(tmp_path, learnable_csv):
    with learnable_csv.open("a", encoding="latin-1") as f:
        f.write('spam,"FREE money prize winner click now claim cash 0!!!",,,\n')
    summary = _train(learnable_csv, tmp_path)
    assert summary["dataset"]["rows_loaded"] == 31
    assert summary["dataset"]["duplicates_removed"] == 1


def test_too_few_rows_per_class_raises(tmp_path):
    csv = tmp_path / "small.csv"
    csv.write_text("v1,v2\nspam,free cash\nham,see you\nham,thanks\n", encoding="latin-1")
    with pytest.raises(ValueError, match="at least 5"):
        _train(csv, tmp_path)


def test_trained_model_is_usable(tmp_path, learnable_csv):
    _train(learnable_csv, tmp_path)
    clf = SpamClassifier.load(tmp_path / "pipe.joblib")
    assert clf.predict("free money prize winner click now claim cash 99")["label"] == "SPAM"
    assert clf.predict("hey are we meeting for lunch tomorrow at noon 99")["label"] == "HAM"
