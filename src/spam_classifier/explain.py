"""Explain a prediction by attributing the model's score to each word."""

from collections import Counter

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion


def _vectorizers(pipeline):
    """Return the (word, char) vectorizers, or None if the model is unsupported."""
    tfidf = pipeline.named_steps["tfidf"]
    if not isinstance(tfidf, FeatureUnion):
        return None
    if not isinstance(pipeline.named_steps["clf"], LogisticRegression):
        return None
    if [name for name, _ in tfidf.transformer_list] != ["word", "char"]:
        return None
    return tuple(vectorizer for _, vectorizer in tfidf.transformer_list)


def _occurrences(words, word_vec, char_vec) -> list[tuple[int, tuple[int, ...]]]:
    """List every known feature occurrence as (feature index, word positions)."""
    # FeatureUnion places the char features after all the word features.
    offset = len(word_vec.vocabulary_)
    char_ngrams = char_vec.build_analyzer()
    tokenize = word_vec.build_tokenizer()

    found, tokens = [], []
    for i, word in enumerate(words):
        # char_wb n-grams never cross whitespace, so each word stands alone.
        for gram in char_ngrams(word):
            if gram in char_vec.vocabulary_:
                found.append((offset + char_vec.vocabulary_[gram], (i,)))
        tokens.extend((token, i) for token in tokenize(word.lower()))

    for token, i in tokens:
        if token in word_vec.vocabulary_:
            found.append((word_vec.vocabulary_[token], (i,)))
    for (first, i), (second, j) in zip(tokens, tokens[1:]):
        pair = f"{first} {second}"
        if pair in word_vec.vocabulary_:
            found.append((word_vec.vocabulary_[pair], (i, j)))
    return found


def explain_words(pipeline, text: str) -> list[dict] | None:
    """Score each word's push toward spam (positive) or ham (negative).

    Scores plus the model intercept equal the model's log-odds. Returns None
    when the pipeline is not the word + character n-gram logistic regression.
    """
    vectorizers = _vectorizers(pipeline)
    if vectorizers is None:
        return None

    row = pipeline.named_steps["tfidf"].transform([text]).tocsr()
    coef = pipeline.named_steps["clf"].coef_[0]
    contribution = dict(zip(row.indices, row.data * coef[row.indices]))

    words = text.split()
    occurrences = _occurrences(words, *vectorizers)
    counts = Counter(feature for feature, _ in occurrences)
    scores = [0.0] * len(words)
    for feature, positions in occurrences:
        share = contribution[feature] / counts[feature] / len(positions)
        for i in positions:
            scores[i] += float(share)
    return [{"word": word, "score": score} for word, score in zip(words, scores)]
