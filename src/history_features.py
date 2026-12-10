"""Признаки из предоставленной семидневной истории просмотров."""

import numpy as np
import pandas as pd


HISTORY_COUNTERS = (
    "user_views_7d",
    "user_item_views_7d",
    "user_logcat_views_7d",
)
HISTORY_COLUMNS = (
    "user_known",
    "user_history_present",
    *HISTORY_COUNTERS,
    "user_logcat_view_share_7d",
    "user_item_hours_since_view",
    "user_logcat_hours_since_view",
    "user_logcat_median_view_price_7d",
    "price_vs_user_logcat_median_7d",
)
HISTORY_FEATURES = (
    *HISTORY_COLUMNS,
    "user_item_viewed_7d",
    *(f"{name}_log1p" for name in HISTORY_COUNTERS),
    "user_price_above_median",
    "user_price_below_median",
    "user_price_deviation_rank",
)


def build_history_features(candidates: pd.DataFrame) -> pd.DataFrame:
    """Вычислить признаки для целых выдач и сохранить порядок строк."""
    features = candidates[list(HISTORY_COLUMNS)].copy()
    item_views = features["user_item_views_7d"]
    features["user_item_viewed_7d"] = (
        item_views.gt(0).astype("boolean").where(item_views.notna())
    )
    for column in HISTORY_COUNTERS:
        features[f"{column}_log1p"] = np.log1p(features[column].astype(float))

    # Готовое логарифмическое отношение сохраняет пропуски медианы и цены.
    price_ratio = features["price_vs_user_logcat_median_7d"].astype(float)
    features["user_price_above_median"] = price_ratio.clip(lower=0)
    features["user_price_below_median"] = (-price_ratio).clip(lower=0)

    # Ранг 1 получают самые близкие к привычной цене предложения.
    deviation = price_ratio.abs().groupby(candidates["search_id"], sort=False)
    features["user_price_deviation_rank"] = deviation.rank(method="dense")
    return features
