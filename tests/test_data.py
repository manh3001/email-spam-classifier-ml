import pandas as pd
import pytest

from spam_classifier.data import deduplicate, load_dataset

CSV_CONTENT = (
    "v1,v2,,,\n"
    "ham,Hello there,,,\n"
    'spam,"Win cash, now!",,,\n'
)


def _write_csv(tmp_path):
    p = tmp_path / "spam.csv"
    p.write_text(CSV_CONTENT, encoding="latin-1")
    return p


def test_loads_two_columns(tmp_path):
    df = load_dataset(_write_csv(tmp_path))
    assert list(df.columns) == ["label", "message"]


def test_maps_labels_to_ints(tmp_path):
    df = load_dataset(_write_csv(tmp_path))
    assert sorted(df["label"].tolist()) == [0, 1]
    assert df["label"].dtype == int


def test_drops_junk_columns(tmp_path):
    df = load_dataset(_write_csv(tmp_path))
    assert df.shape == (2, 2)


def test_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_dataset(tmp_path / "nope.csv")


def test_missing_columns_raises(tmp_path):
    p = tmp_path / "bad.csv"
    p.write_text("a,b\n1,2\n", encoding="latin-1")
    with pytest.raises(ValueError):
        load_dataset(p)


def test_unknown_label_raises(tmp_path):
    p = tmp_path / "weird.csv"
    p.write_text("v1,v2\nbogus,hello there\n", encoding="latin-1")
    with pytest.raises(ValueError):
        load_dataset(p)


def test_deduplicate_ignores_case_and_punctuation_and_keeps_original_text():
    df = pd.DataFrame({"label": [1, 1, 0],
                       "message": ["WIN cash!!!", "win cash", "See you."]})
    out = deduplicate(df)
    assert out["message"].tolist() == ["WIN cash!!!", "See you."]
    assert out.index.tolist() == [0, 1]


def test_deduplicate_warns_on_conflicting_labels_and_keeps_first(caplog):
    df = pd.DataFrame({"label": [1, 0], "message": ["Call me", "call me!"]})
    with caplog.at_level("WARNING"):
        out = deduplicate(df)
    assert out["label"].tolist() == [1]
    assert "1 duplicated message(s) with conflicting labels" in caplog.text
