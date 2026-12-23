import joblib

from spam_classifier.cli import main


def _train(csv, model):
    return main(["train", "--data", str(csv), "--model", str(model),
                 "--test-size", "0.4", "--seed", "0"])


def test_train_then_predict_message(tmp_path, learnable_csv, capsys):
    model = tmp_path / "m.joblib"
    assert _train(learnable_csv, model) == 0
    assert model.exists()
    capsys.readouterr()

    rc = main(["predict", "free money prize winner click now claim cash 99",
               "--model", str(model)])
    assert rc == 0
    assert "[SPAM]" in capsys.readouterr().out


def test_train_writes_metrics_beside_custom_model(tmp_path, learnable_csv):
    model = tmp_path / "custom" / "m.joblib"
    assert _train(learnable_csv, model) == 0
    assert (tmp_path / "custom" / "metrics.json").exists()


def test_predict_from_file(tmp_path, learnable_csv, capsys):
    model = tmp_path / "m.joblib"
    _train(learnable_csv, model)
    capsys.readouterr()
    msgs = tmp_path / "msgs.txt"
    msgs.write_text("free prize now\nsee you tomorrow\n", encoding="utf-8")

    rc = main(["predict", "--file", str(msgs), "--model", str(model)])
    assert rc == 0
    out = capsys.readouterr().out
    assert out.count("[SPAM]") + out.count("[HAM]") == 2


def test_predict_with_old_model_format_errors(tmp_path, capsys):
    model = tmp_path / "old.joblib"
    joblib.dump("not a model artifact", model)
    assert main(["predict", "hello", "--model", str(model)]) == 1
    assert "spam-classify train" in capsys.readouterr().err


def test_predict_without_model_errors(tmp_path, capsys):
    rc = main(["predict", "hello", "--model", str(tmp_path / "none.joblib")])
    assert rc != 0
    assert "Error" in capsys.readouterr().err
