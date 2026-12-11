import pandas as pd
import pytest

from src.blend import blend_scores


@pytest.mark.parametrize(
    ("weight", "expected"),
    [(0.25, [15 / 32, 1, 23 / 32, 27 / 32, 15 / 32]),
     (0.50, [9 / 16, 1, 9 / 16, 13 / 16, 9 / 16])],
)
def test_blend_uses_percentiles_with_average_ties_within_each_search(
    weight: float, expected: list[float]
) -> None:
    scores = pd.DataFrame(
        {"E007": [10, 100, 20, 20, 10], "E009": [30, 200, 10, 30, 30]},
        index=[1, 2, 3, 4, 5],
    )
    search_ids = pd.Series(["a", "b", "a", "a", "a"], index=scores.index)

    pd.testing.assert_series_equal(
        blend_scores(scores, search_ids, weight),
        pd.Series(expected, index=scores.index),
    )
