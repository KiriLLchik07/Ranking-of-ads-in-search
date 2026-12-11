"""Проверка зафиксированных финалистов на отложенном дне."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from pack_submission import align_predictions
from src.features import KEY_COLUMNS
from src.history_analysis import paired_intervals
from src.metric import ndcg_by_search


EXPERIMENTS = {
    2: ("E007", "E008"),
    3: ("E007", "E008"),
    4: ("E012", "E013", "E014"),
}
RECENCY = "user_logcat_hours_since_view"


def compare_day(
    cache: Path, experiments: Path, day: int, models: tuple[str, ...]
) -> pd.DataFrame:
    keys = list(KEY_COLUMNS)
    rows = pd.read_parquet(
        cache / f"day-{day}.parquet",
        columns=[*keys, "category", RECENCY, "target"],
    )
    evaluation = rows[[*keys, "target"]]
    results = {}
    for experiment in models:
        folder = experiments / experiment / f"day-{day}"
        predictions = pd.read_parquet(folder / "predictions.parquet")
        aligned = align_predictions(rows[keys], predictions)
        values = ndcg_by_search(evaluation.assign(score=aligned["score"]))
        metrics = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
        if len(values) != metrics["evaluated_searches"] or not np.isclose(
            values.mean(), metrics["ndcg_at_10"], rtol=0, atol=1e-12
        ):
            raise ValueError(f"Не совпала метрика {experiment}, день {day}")
        results[experiment] = values

    groups = rows.groupby("search_id", sort=False)
    if groups["category"].nunique(dropna=False).gt(1).any():
        raise ValueError("У одной выдачи несколько категорий")
    by_search = pd.DataFrame(results)
    by_search["category"] = groups["category"].first().astype("string").fillna("нет")
    recency = pd.cut(
        groups[RECENCY].min(),
        [-np.inf, 24, 72, np.inf],
        labels=["до 24 ч", "24-72 ч", "более 72 ч"],
    )
    by_search["recency"] = recency.astype("string").fillna("нет данных")
    contacts = rows["target"].eq(3).groupby(rows["search_id"]).sum()
    by_search["contacts"] = contacts.clip(upper=2).map({0: "0", 1: "1", 2: "2+"})
    return by_search


def summarize_segments(
    by_search: pd.DataFrame, baseline: str, candidate: str, categories: pd.Index
) -> pd.DataFrame:
    delta = by_search[candidate] - by_search[baseline]
    segments = by_search[["category", "recency", "contacts"]].copy()
    segments["category"] = segments["category"].where(
        segments["category"].isin(categories), "остальные"
    )
    summaries = []
    for dimension, labels in segments.items():
        summary = delta.groupby(labels).agg(searches="size", delta="mean", total="sum")
        summary["contribution"] = summary.pop("total") / len(by_search)
        summary.index.name = "segment"
        summaries.append(summary.reset_index().assign(dimension=dimension))
    return pd.concat(summaries, ignore_index=True)


def main() -> None:
    experiments = Path("artifacts/experiments")
    root = experiments / "E013"
    output = root / "analysis"
    if output.exists():
        raise FileExistsError(output)
    config = json.loads((root / "config.json").read_text(encoding="utf-8"))
    cache = Path(config["prepared_train"])
    days = {
        day: compare_day(cache, experiments, day, models)
        for day, models in EXPERIMENTS.items()
    }
    development_categories = pd.concat([days[day]["category"] for day in (2, 3)])
    categories = development_categories.value_counts().head(5).index

    with TemporaryDirectory(dir=root) as directory:
        staging = Path(directory) / "analysis"
        for day, by_search in days.items():
            folder = staging / f"day-{day}"
            folder.mkdir(parents=True)
            baseline, candidate, *controls = EXPERIMENTS[day]
            comparisons = [(model, baseline) for model in (candidate, *controls)]
            paired_intervals(by_search, comparisons).to_csv(
                folder / "paired-intervals.csv", index=False
            )
            summary = summarize_segments(by_search, baseline, candidate, categories)
            summary.to_csv(folder / "segments.csv", index=False)
            by_search.to_parquet(folder / "per-search.parquet")
        staging.rename(output)


if __name__ == "__main__":
    main()
