from sklearn.pipeline import Pipeline

from spam_classifier.model import build_pipelines


def test_returns_all_candidates():
    assert set(build_pipelines()) == {
        "naive_bayes", "logistic_regression", "logistic_regression_ngrams",
    }


def test_baselines_clean_raw_text():
    for name in ("naive_bayes", "logistic_regression"):
        analyze = build_pipelines()[name].named_steps["tfidf"].build_analyzer()
        assert analyze("FR-EE prize!!!") == ["free", "prize"]


def test_ngram_model_keeps_symbols():
    pipe = build_pipelines()["logistic_regression_ngrams"]
    pipe.fit(["WIN £100!!!", "see you tomorrow"], [1, 0])
    features = pipe.named_steps["tfidf"].get_feature_names_out()
    assert any("£" in f for f in features)
    assert any("!" in f for f in features)


def test_are_pipelines_with_expected_steps():
    for pipe in build_pipelines().values():
        assert isinstance(pipe, Pipeline)
        assert [name for name, _ in pipe.steps] == ["tfidf", "clf"]


def test_can_fit_and_predict():
    pipe = build_pipelines()["naive_bayes"]
    pipe.fit(["win free money", "see you tomorrow", "free cash now"], [1, 0, 1])
    assert pipe.predict(["free money"]).shape == (1,)
