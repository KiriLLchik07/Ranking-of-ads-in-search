"""Табличные признаки первого группового ранжировщика."""

import pandas as pd


KEY_COLUMNS = ("search_id", "item_id")
BASE_FEATURES = ("pctr", "price", "item_age_days", "category", "location_id")


def build_features(candidates: pd.DataFrame) -> pd.DataFrame:
    """Вернуть ключи и признаки в исходном порядке строк.

    На входе должны быть целые выдачи. Ключи нужны для группировки
    и соединения с прогнозами. Метка target для расчёта не нужна.
    Ранги и процентили учитывают только известные значения поля.
    """
    columns = [*KEY_COLUMNS, *BASE_FEATURES]
    features = candidates[columns].reset_index(drop=True)
    features = features.astype(dict.fromkeys(KEY_COLUMNS, "string"))
    keys = features[list(KEY_COLUMNS)]
    if keys.isna().any().any() or keys.eq("").any().any():
        raise ValueError("Ожидаются непустые идентификаторы")
    if keys.duplicated().any():
        raise ValueError("Пара search_id,item_id повторяется")

    searches = features.groupby("search_id", sort=False)
    pctr = searches["pctr"]
    features["search_size"] = pctr.transform("size").astype("uint32")

    # При равных pctr порядок объявлений совпадает с правилами оценивания.
    ranked = features.loc[features["pctr"].notna(), [*KEY_COLUMNS, "pctr"]]
    ranked = ranked.sort_values(["pctr", "item_id"], ascending=[False, True])
    positions = ranked.groupby("search_id", sort=False).cumcount() + 1
    features["pctr_rank"] = positions.reindex(features.index).astype("UInt32")
    counts = pctr.transform("count")
    features["pctr_percentile"] = (
        counts - features["pctr_rank"] + 1
    ) / counts
    features["pctr_gap_to_best"] = pctr.transform("max") - features["pctr"]

    # Одинаковые цены и возрасты получают одинаковый процентиль.
    for column in ("price", "item_age_days"):
        features[f"{column}_percentile"] = searches[column].rank(
            method="average", pct=True
        )

    for column in BASE_FEATURES:
        features[f"{column}_is_missing"] = features[column].isna()
    features["price_is_zero"] = features["price"].eq(0).fillna(False)

    features.index = candidates.index
    return features
