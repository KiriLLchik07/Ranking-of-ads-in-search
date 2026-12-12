"""Метрика ранжирования по правилам задания."""

import numpy as np
import pandas as pd


def _discounted_gain(ranked: pd.DataFrame) -> pd.Series:
    positions = ranked.groupby("search_id", sort=False).cumcount() + 1
    in_top = positions.le(10)
    top = ranked.loc[in_top]
    gains = top["target"] / np.log2(positions.loc[in_top] + 1)

    return gains.groupby(top["search_id"], sort=False).sum()


def ndcg_by_search(predictions: pd.DataFrame) -> pd.Series:
    """Вернуть NDCG@10 каждой выдачи с действием по ключу search_id."""
    rows = predictions[["search_id", "item_id", "score", "target"]]
    rows = rows.assign(item_id=rows["item_id"].astype("string"))
    ranked = rows.sort_values(["score", "item_id"], ascending=[False, True])
    ideal = rows.sort_values("target", ascending=False)

    dcg = _discounted_gain(ranked)
    idcg = _discounted_gain(ideal)
    positive = idcg[idcg.gt(0)]
    return dcg.reindex(positive.index).div(positive)


def ndcg_at_10(predictions: pd.DataFrame) -> float:
    """Средний NDCG@10 по выдачам с действием, NaN для пустого среднего."""
    values = ndcg_by_search(predictions)
    return float(values.mean()) if not values.empty else float("nan")
