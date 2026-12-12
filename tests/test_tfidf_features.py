from pathlib import Path

import numpy as np
import pandas as pd

from src.tfidf_features import (
    TFIDF_FEATURE,
    fit_and_score_tfidf,
    fit_tfidf_vocabulary,
    load_or_build_tfidf,
    score_tfidf,
)


PARAMETERS = {
    "analyzer": "char", "ngram_range": [3, 5], "max_features": 100,
    "min_df": 1, "norm": "l2", "lowercase": False,
}


def test_tfidf_scores_pairs_with_vocabulary_from_train_titles() -> None:
    train = pd.DataFrame({
        "query": ["редкий", "Фильтр", "фильтр"],
        "title": ["фильтр", "фильтр", "ФИЛЬТР"],
    })
    validation = pd.DataFrame({
        "query": ["ФИЛЬТР", "принтер", None],
        "title": ["фильтр", "принтер", "фильтр"],
    })

    vectorizer, scores, info = fit_and_score_tfidf(
        train, validation, PARAMETERS, batch_size=2
    )

    assert "фил" in vectorizer.vocabulary_
    assert "ред" not in vectorizer.vocabulary_
    assert "при" not in vectorizer.vocabulary_
    assert info["fit_titles"] == 1 and info["unique_pairs"] == 4
    np.testing.assert_allclose(scores, [0, 1, 1, 1, 0, np.nan], atol=1e-6)


def test_tfidf_cache_separates_train_and_validation(tmp_path: Path) -> None:
    rows = pd.DataFrame({
        "search_id": ["001", "002", "003"],
        "item_id": ["01", "02", "03"],
        "query": ["фильтр", "принтер", "принтер"],
        "title": ["фильтр", "принтер", "принтер"],
    })
    settings = {
        "cache_root": str(tmp_path), "batch_size": 2, "random_seed": 42,
        "vectorizer": PARAMETERS,
    }

    train, validation = rows.iloc[:1], rows.iloc[1:]
    _, first, info = load_or_build_tfidf(train, validation, settings)
    _, again, reused = load_or_build_tfidf(train, validation, settings)
    _, second, changed = load_or_build_tfidf(
        rows.iloc[:2], rows.iloc[2:], settings
    )

    assert info == reused and info["cache"] != changed["cache"]
    pd.testing.assert_frame_equal(first, again)
    assert first[TFIDF_FEATURE].tolist() == [0, 0]
    np.testing.assert_allclose(second[TFIDF_FEATURE], [1], atol=1e-6)


def test_daily_batches_match_joint_tfidf_for_the_same_vocabulary() -> None:
    train_days = [
        pd.DataFrame({"query": ["фильтр", "машина"], "title": ["фильтр", "машина"]}),
        pd.DataFrame({"query": ["машина", None], "title": ["МАШИНА", "каталог"]}),
    ]
    test = pd.DataFrame({"query": ["фильтр", "принтер"], "title": ["фильтр новый", "принтер"]})
    train = pd.concat(train_days, ignore_index=True)
    expected, expected_scores, _ = fit_and_score_tfidf(
        train, test, PARAMETERS, batch_size=2, max_fit_titles=2,
    )
    actual, info = fit_tfidf_vocabulary(
        (rows["title"] for rows in train_days), PARAMETERS, max_fit_titles=2,
    )
    actual_scores = np.concatenate([
        score_tfidf(rows, actual, 2)[0] for rows in [*train_days, test]
    ])
    assert info["available_train_titles"] == 3 and info["fit_titles"] == 2
    assert actual.vocabulary_ == expected.vocabulary_
    assert "при" not in actual.vocabulary_
    np.testing.assert_array_equal(actual.idf_, expected.idf_)
    np.testing.assert_allclose(actual_scores, expected_scores, rtol=0, atol=1e-7)
