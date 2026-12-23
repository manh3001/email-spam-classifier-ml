import json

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


def test_trained_model_is_usable(tmp_path, learnable_csv):
    _train(learnable_csv, tmp_path)
    clf = SpamClassifier.load(tmp_path / "pipe.joblib")
    assert clf.predict("free money prize winner click now claim cash 99")["label"] == "SPAM"
    assert clf.predict("hey are we meeting for lunch tomorrow at noon 99")["label"] == "HAM"
