import pandas as pd
import pytest

from src.history_features import (
    HISTORY_COLUMNS,
    HISTORY_FEATURES,
    build_history_features,
)


def test_history_preserves_known_zeros_and_unavailable_values() -> None:
    rows = pd.DataFrame({
        "search_id": ["001", "002", "003"],
        "user_known": [1, 1, None],
        "user_history_present": [0, 1, None],
        "user_views_7d": [0, 7, None],
        "user_item_views_7d": [0, 2, None],
        "user_logcat_views_7d": [0, 0, None],
        "user_logcat_view_share_7d": [None, 0, None],
        "user_item_hours_since_view": [None, 6, None],
        "user_logcat_hours_since_view": [None, None, None],
        "user_logcat_median_view_price_7d": [None, None, None],
        "price_vs_user_logcat_median_7d": [None, None, None],
    })

    features = build_history_features(rows)

    assert tuple(features.columns) == HISTORY_FEATURES
    assert features["user_history_present"].iloc[:2].tolist() == [0, 1]
    assert features["user_item_viewed_7d"].iloc[:2].tolist() == [False, True]
    assert features["user_views_7d_log1p"].iloc[:2].tolist() == pytest.approx(
        [0, 2.07944154]
    )
    assert features["user_logcat_view_share_7d"].iloc[1] == 0
    assert features.iloc[2].isna().all()
    assert features["user_logcat_median_view_price_7d"].isna().all()
    assert features["user_price_deviation_rank"].isna().all()


def test_price_deviation_uses_direction_and_ranks_within_search() -> None:
    rows = pd.DataFrame({name: [1] * 6 for name in HISTORY_COLUMNS})
    rows["search_id"] = ["001", "002", "001", "001", "001", "001"]
    ratios = [0.2, 0.8, -0.5, -0.2, 0, None]
    rows["price_vs_user_logcat_median_7d"] = ratios
    rows.index = [9, 0, 9, 1, 4, 8]

    features = build_history_features(rows)

    assert features.index.equals(rows.index)
    assert features["user_price_above_median"].iloc[:5].tolist() == [
        0.2, 0.8, 0, 0, 0
    ]
    assert features["user_price_below_median"].iloc[:5].tolist() == [
        0, 0, 0.5, 0.2, 0
    ]
    assert features["user_price_deviation_rank"].iloc[:5].tolist() == [
        2, 1, 3, 2, 1
    ]
    assert features.iloc[-1][[
        "user_price_above_median", "user_price_below_median",
        "user_price_deviation_rank",
    ]].isna().all()
