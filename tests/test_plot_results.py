import json
import runpy
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "plot_results.py"


def test_writes_both_charts(tmp_path):
    scores = {"spam_f1": 0.9, "spam_precision": 0.95, "spam_recall": 0.85}
    metrics = tmp_path / "metrics.json"
    metrics.write_text(json.dumps({
        "best_model": "logistic_regression_ngrams",
        "cv": {"naive_bayes": scores, "logistic_regression_ngrams": scores},
        "confusion_matrix": {"tn": 90, "fp": 1, "fn": 2, "tp": 7},
    }), encoding="utf-8")

    main = runpy.run_path(str(SCRIPT))["main"]
    main(["--metrics", str(metrics), "--out", str(tmp_path / "images")])

    for name in ("model-comparison.png", "confusion-matrix.png"):
        assert (tmp_path / "images" / name).read_bytes().startswith(b"\x89PNG")
