import pandas as pd
import pytest

from src.features import build_features


def test_features_use_whole_searches_and_preserve_candidate_order() -> None:
    rows = pd.DataFrame({
        "search_id": ["001", "002", "001", "001"],
        "item_id": ["2", "2", "10", "3"],
        "pctr": [0.8, 0.9, 0.8, 0.2],
        "price": [20, 10, 0, 20],
        "item_age_days": [3, 5, 1, 2],
        "category": [3, 4, 3, 3],
        "location_id": [11, 12, 12, 13],
        "target": [3, 0, 0, 1],
    }, index=[20, 10, 20, 30])

    features = build_features(rows)

    assert features.index.equals(rows.index)
    assert features[["search_id", "item_id"]].values.tolist() == [
        ["001", "2"], ["002", "2"], ["001", "10"], ["001", "3"]
    ]
    assert features["pctr"].tolist() == [0.8, 0.9, 0.8, 0.2]
    assert features["price"].tolist() == [20, 10, 0, 20]
    assert features["item_age_days"].tolist() == [3, 5, 1, 2]
    assert features["category"].tolist() == [3, 4, 3, 3]
    assert features["location_id"].tolist() == [11, 12, 12, 13]
    assert "target" not in features
    assert features["search_size"].tolist() == [3, 1, 3, 3]
    assert features["pctr_rank"].tolist() == [2, 1, 1, 3]
    assert features["pctr_percentile"].tolist() == pytest.approx(
        [2 / 3, 1, 1, 1 / 3]
    )
    gaps = features["pctr_gap_to_best"].tolist()
    assert gaps == pytest.approx([0, 0, 0, 0.6])
    assert features["price_percentile"].tolist() == pytest.approx(
        [2.5 / 3, 1, 1 / 3, 2.5 / 3]
    )
    assert features["item_age_days_percentile"].tolist() == pytest.approx(
        [1, 1, 1 / 3, 2 / 3]
    )


def test_missing_values_and_known_zero_stay_distinct() -> None:
    rows = pd.DataFrame({
        "search_id": ["a", "a", "b"],
        "item_id": ["1", "2", "2"],
        "pctr": [None, 0.0, None],
        "price": [0, None, None],
        "item_age_days": [None, 3.0, None],
        "category": [1, 1, None],
        "location_id": [10, None, None],
    }).astype({"price": "UInt32"})

    features = build_features(rows)

    assert features["price_is_zero"].tolist() == [True, False, False]
    assert features["price_is_missing"].tolist() == [False, True, True]
    assert features["pctr_is_missing"].tolist() == [True, False, True]
    assert features["item_age_days_is_missing"].tolist() == [True, False, True]
    assert features["category_is_missing"].tolist() == [False, False, True]
    assert features["location_id_is_missing"].tolist() == [False, True, True]
    assert features["search_size"].tolist() == [2, 2, 1]
    for column in ("pctr_rank", "pctr_percentile", "pctr_gap_to_best"):
        assert features[column].isna().tolist() == [True, False, True]
    assert features.loc[1, "pctr_rank"] == 1
    assert features.loc[1, "pctr_percentile"] == 1
    assert features.loc[1, "pctr_gap_to_best"] == 0
    assert features["price_percentile"].isna().tolist() == [False, True, True]
    assert features.loc[0, "price_percentile"] == 1
    age_percentile_missing = features["item_age_days_percentile"].isna()
    assert age_percentile_missing.tolist() == [True, False, True]
