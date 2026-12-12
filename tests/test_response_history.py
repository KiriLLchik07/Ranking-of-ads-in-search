import pandas as pd
import pytest

from src.response_history import compare_split, rerank, response_statistics


def test_smoothed_statistics_keep_prior_for_new_and_empty_keys() -> None:
    source = pd.DataFrame({
        "query": ["Дрель", "дрель!", ""], "title": ["Bosch", "BOSCH", "другое"],
        "target": [3, 0, 0],
    })
    candidates = pd.DataFrame({
        "query": ["дрель", "пила", ""], "title": ["bosch", "bosch", "другое"],
    }, index=[3, 5, 6])
    stats = response_statistics(source, candidates, "query_title", prior_weight=20)

    assert stats.index.equals(candidates.index)
    assert stats["impressions"].tolist() == [2, 0, 0]
    assert stats["response"].tolist() == pytest.approx([23 / 22, 1, 1])


def test_history_rejects_unclosed_day_and_keeps_scores_without_signal() -> None:
    with pytest.raises(ValueError, match="Окно разметки"):
        compare_split({}, {"validation_day": 3, "train_days": [0, 2]}, None, None)

    base = pd.Series([42.0, 0.1, 7.0, 2.0])
    predicted = rerank(
        base, pd.Series(["a", "a", "b", "b"]), pd.Series([1.0, 1.0, 0.0, 1.0]), 0.1
    )
    assert predicted.tolist() == pytest.approx([42, 0.1, 0.95, 0.55])
