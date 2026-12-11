from math import log
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.idf_features import IDF_COVERAGE, fit_idf, load_or_build_idf_coverage


def test_idf_counts_each_unique_normalized_title_and_word_once() -> None:
    titles = pd.Series(["Дрель BOSCH BOSCH", "дрель bosch bosch!", "Дрель Makita", None])
    weights, unknown, count = fit_idf(titles)

    assert count == 2
    assert weights == pytest.approx(
        {"дрель": 1, "bosch": log(3 / 2) + 1, "makita": log(3 / 2) + 1}
    )
    assert unknown == pytest.approx(log(3) + 1)


def test_coverage_respects_unknown_tokens_empty_text_and_cache(tmp_path: Path) -> None:
    train = pd.DataFrame({
        "search_id": ["train"], "item_id": ["1"], "query": ["дрель"],
        "title": ["дрель"],
    })
    validation = pd.DataFrame({
        "search_id": ["val"] * 5, "item_id": list("12345"),
        "query": ["дрель новая новая", "новая", "дрель", "[скрыто]", "дрель"],
        "title": ["дрель", "новая", "пила", "дрель", None],
    }, index=[4, 3, 2, 1, 0])
    fit_titles = train["title"]
    _, scored, info = load_or_build_idf_coverage(fit_titles, train, validation, tmp_path)
    _, cached, cache_info = load_or_build_idf_coverage(fit_titles, train, validation, tmp_path)

    assert scored.index.equals(validation.index)
    assert info == cache_info
    assert info["vocabulary_size"] == 1
    np.testing.assert_allclose(
        scored[IDF_COVERAGE], [1 / (2 + log(2)), 1, 0, np.nan, np.nan]
    )
    pd.testing.assert_series_equal(scored[IDF_COVERAGE], cached[IDF_COVERAGE])

    expanded_titles = pd.Series(["дрель", "дрель новая"])
    _, expanded, expanded_info = load_or_build_idf_coverage(
        expanded_titles, train, validation, tmp_path
    )
    assert info["cache"] != expanded_info["cache"]
    assert expanded[IDF_COVERAGE].iloc[0] == pytest.approx(1 / (2 + log(3 / 2)))
