"""Контекст объявления по показам до текущего дня."""

from pathlib import Path

import pandas as pd


PAST_IMPRESSIONS = "item_past_impressions"
PAST_PCTR_DELTA = "item_pctr_delta_to_past_median"
REPEAT_FEATURES = (PAST_IMPRESSIONS, PAST_PCTR_DELTA)


def past_pctr_context(
    candidates: pd.DataFrame, source: pd.DataFrame, day: int
) -> pd.DataFrame:
    """Вернуть счётчик показов и отклонение от медианы известного pctr."""
    if not candidates["day"].eq(day).all() or not source["day"].lt(day).all():
        raise ValueError("Для контекста допустимы только показы прошлых дней")
    if not set(candidates["search_id"]).isdisjoint(source["search_id"]):
        raise ValueError("Прошлые и текущие выдачи пересекаются")
    grouped = source.groupby("item_id", sort=False)["pctr"].agg(
        impressions="size", measured="count", median="median"
    )
    stats = candidates[["item_id"]].join(grouped, on="item_id", validate="many_to_one")
    return pd.DataFrame({
        PAST_IMPRESSIONS: stats["impressions"].fillna(0).astype("int32"),
        PAST_PCTR_DELTA: (candidates["pctr"] - stats["median"]).astype("float32"),
        "past_pctr_count": stats["measured"].fillna(0).astype("int32"),
    }, index=candidates.index)


def build_past_pctr(rows: pd.DataFrame, cache: Path) -> pd.DataFrame:
    """Использовать данные только до дня каждой строки, включая дни без меток модели."""
    columns = ["search_id", "item_id", "pctr", "day"]
    days = rows["day"].unique()
    history = [
        pd.read_parquet(cache / f"day-{past}.parquet", columns=columns)
        for past in range(int(max(days)))
    ]
    features = []
    for day, part in rows.groupby("day", sort=False):
        earlier = pd.concat(history[:day], ignore_index=True) if day else part.iloc[:0]
        features.append(past_pctr_context(part, earlier, int(day)))
    return pd.concat(features).reindex(rows.index)


def repeat_signal(context: pd.DataFrame, shrinkage: float) -> pd.Series:
    """Ослабить поправку, когда известен pctr лишь нескольких прошлых показов."""
    count = context["past_pctr_count"]
    return context[PAST_PCTR_DELTA].fillna(0) * (count / (count + shrinkage))
