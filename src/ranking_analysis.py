"""Парное сравнение сохранённых прогнозов на разработочных днях."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRanker

from pack_submission import CANDIDATE_KEY, align_predictions
from src.metric import ndcg_by_search
from src.train import load_split, make_rank_pool


def search_scores(root: Path, day: int) -> pd.DataFrame:
    """Свести размер, тип действия и оценки моделей по каждой выдаче."""
    cache = root / "artifacts/cache/csv-days-v1/train"
    rows = pd.read_parquet(
        cache / f"day-{day}.parquet",
        columns=[*CANDIDATE_KEY, "pctr", "target"],
    )
    labels = rows.groupby("search_id")["target"]
    groups = pd.DataFrame({"size": labels.size(), "max_target": labels.max()})
    groups = groups.loc[groups.max_target.gt(0)].copy()
    for experiment in ("E001", "E002", "E004"):
        folder = root / "artifacts/experiments" / experiment / f"day-{day}"
        stored = pd.read_parquet(folder / "predictions.parquet")
        aligned = align_predictions(rows[CANDIDATE_KEY], stored)
        if experiment == "E001" and not np.array_equal(
            aligned.score, rows.pctr
        ):
            raise ValueError("Скоры E001 расходятся с исходным pctr")
        aligned["target"] = rows["target"].to_numpy()
        groups[experiment] = ndcg_by_search(aligned)
        metrics = json.loads((folder / "metrics.json").read_text("utf-8"))
        if groups[experiment].isna().any() or not np.isclose(
            groups[experiment].mean(), metrics["ndcg_at_10"],
            rtol=0, atol=1e-12,
        ):
            raise ValueError(f"Ошибка сверки метрики {experiment}, день {day}")
        if experiment == "E004":
            ranked = aligned.assign(pctr=rows.pctr.to_numpy()).sort_values(
                ["search_id", "pctr", "item_id"], ascending=[True, False, True]
            )
            steps = ranked.groupby("search_id")[["pctr", "score"]].diff()
            distinct = steps.pctr.lt(0)
            flags = pd.DataFrame({
                "distinct_pairs": distinct,
                "tied_pairs": distinct & steps.score.eq(0),
                "reversed_pairs": distinct & steps.score.gt(0),
            })
            groups = groups.join(flags.groupby(ranked.search_id).sum())
    groups["delta"] = groups.E002 - groups.E001
    groups["day"] = day
    return groups.reset_index()


def day_zero_model_on_day_three(root: Path) -> pd.Series:
    """Оценить сохранённую модель дня 0 на тех же выдачах дня 3."""
    _, rows = load_split(root / "artifacts/cache/csv-days-v1/train", [0], 3)
    folder = root / "artifacts/experiments/E002/day-2"
    model = CatBoostRanker().load_model(folder / "model.cbm")
    ordered, pool = make_rank_pool(rows, model.feature_names_)
    return ndcg_by_search(ordered.assign(score=model.predict(pool)))


def summarize(groups: pd.DataFrame, segment: pd.Series) -> pd.DataFrame:
    """Вклад среза равен сумме его разниц, делённой на число выдач дня."""
    result = groups.groupby(["day", segment.rename("segment")]).agg(
        searches=("delta", "size"),
        pctr=("E001", "mean"),
        catboost=("E002", "mean"),
        delta=("delta", "mean"),
    )
    counts = result.groupby(level="day")["searches"].transform("sum")
    result["contribution"] = result.delta * result.searches / counts
    return result


def bootstrap_deltas(groups: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """Интервалы при фиксированных прогнозах, с ресэмплированием выдач."""
    rng = np.random.default_rng(seed)
    samples = {}
    for day, rows in groups.groupby("day"):
        delta = rows.delta.to_numpy()
        samples[day] = rng.choice(delta, (1000, len(delta))).mean(axis=1)
    samples["3 − 2"] = samples[3] - samples[2]
    return pd.DataFrame({
        day: np.quantile(means, [0.025, 0.975])
        for day, means in samples.items()
    }, index=["2,5%", "97,5%"])
