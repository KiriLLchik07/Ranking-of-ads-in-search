from math import isnan, log2

import pandas as pd
import pytest

from src.metric import ndcg_at_10, ndcg_by_search


COLUMNS = ["search_id", "item_id", "score", "target"]


@pytest.mark.parametrize("size", [0, 1])
def test_no_evaluated_searches_with_nullable_target(size: int) -> None:
    rows = pd.DataFrame([("a", "1", 0.1, 0)] * size, columns=COLUMNS)
    rows["target"] = rows["target"].astype("UInt8")

    assert ndcg_by_search(rows).empty
    assert isnan(ndcg_at_10(rows))


def test_linear_gain_with_reversed_order() -> None:
    predictions = pd.DataFrame(
        [("a", "1", 0.9, 1), ("a", "2", 0.1, 3)], columns=COLUMNS
    )
    expected = (1 + 3 / log2(3)) / (3 + 1 / log2(3))

    assert ndcg_at_10(predictions) == pytest.approx(expected)


def test_score_tie_uses_lexicographic_item_id() -> None:
    predictions = pd.DataFrame(
        [("a", "2", 1, 3), ("a", "10", 1, 0)], columns=COLUMNS
    )

    assert ndcg_at_10(predictions) == pytest.approx(1 / log2(3))


def test_search_without_actions_is_excluded() -> None:
    predictions = pd.DataFrame(
        [("a", "2", 1, 3), ("b", "1", 2, 0), ("a", "10", 1, 0)],
        columns=COLUMNS,
    )

    assert ndcg_at_10(predictions) == pytest.approx(1 / log2(3))


def test_action_at_position_eleven_adds_no_gain() -> None:
    predictions = pd.DataFrame(
        [
            ("a", str(rank), -rank, 3 if rank == 11 else 0)
            for rank in range(1, 12)
        ],
        columns=COLUMNS,
    )

    assert ndcg_at_10(predictions) == 0


def test_per_search_results_keep_ids_and_exclude_zero_ideal_gain() -> None:
    predictions = pd.DataFrame(
        [("b", "1", 1, 0), ("a", "2", 1, 3), ("c", "1", 1, 1),
         ("a", "10", 1, 0)], columns=COLUMNS,
    )
    assert ndcg_by_search(predictions).to_dict() == pytest.approx(
        {"a": 1 / log2(3), "c": 1.0}
    )
