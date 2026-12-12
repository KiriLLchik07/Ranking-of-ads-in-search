"""Парное сравнение текстовых признаков на разработочных разбиениях."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from pack_submission import align_predictions
from src.features import KEY_COLUMNS
from src.history_analysis import paired_intervals
from src.metric import ndcg_by_search
from src.text_features import normalize_text


TEXT_EXPERIMENTS = {
    "E008": "tfidf_gain", "E016": "idf_gain", "E019": "local_idf_gain",
    "E020": "title_coverage_gain", "E021": "bigram_gain",
}


def normalized_queries(queries: pd.Series) -> pd.Series:
    raw = queries.fillna("")
    normalized = {value: normalize_text(value)[0] for value in raw.unique()}
    return raw.map(normalized)


def seen_queries(cache: Path, train_days: list[int]) -> set[str]:
    """Собрать запросы из тех выдач, на которых обучался ранжировщик."""
    known = set()
    for day in train_days:
        rows = pd.read_parquet(
            cache / f"day-{day}.parquet",
            columns=["search_id", "query", "target"],
        )
        labels = rows.groupby("search_id", sort=False)["target"]
        used = labels.transform("min").ne(labels.transform("max"))
        queries = rows.loc[used, "query"].drop_duplicates()
        known.update(normalized_queries(queries))
    return known - {""}


def analyze_day(
    experiments: Path, cache: Path, split: dict, destination: Path,
    candidate: str = "E008",
) -> None:
    day = split["validation_day"]
    models = ("E005", "E007", candidate)
    keys = list(KEY_COLUMNS)
    rows = pd.read_parquet(
        cache / f"day-{day}.parquet", columns=[*keys, "query", "target"]
    )
    evaluation = rows[[*keys, "target"]]
    results = {}
    for experiment in models:
        folder = experiments / experiment / f"day-{day}"
        scores = pd.read_parquet(folder / "predictions.parquet")
        aligned = align_predictions(rows[keys], scores)
        frame = evaluation.assign(score=aligned.score)
        results[experiment] = ndcg_by_search(frame)
        metrics = json.loads((folder / "metrics.json").read_text("utf-8"))
        value = results[experiment].mean()
        if len(results[experiment]) != metrics["evaluated_searches"] or not np.isclose(
            value, metrics["ndcg_at_10"], rtol=0, atol=1e-12
        ):
            raise ValueError(f"Не совпала метрика {experiment}, день {day}")

    # Один запрос на выдачу. Действия используются только для анализа срезов.
    groups = rows.groupby("search_id", sort=False)
    if groups["query"].nunique(dropna=False).gt(1).any():
        raise ValueError("У одной выдачи несколько запросов")
    query = normalized_queries(groups["query"].first())
    known = seen_queries(cache, split["train_days"])
    query_slice = pd.Series("новый запрос", index=query.index)
    query_slice.loc[query.isin(known)] = "знакомый запрос"
    query_slice.loc[query.eq("")] = "пустой запрос"
    contact = groups["target"].max().eq(3).map({
        True: "с контактом", False: "без контакта"
    })

    by_search = pd.DataFrame(results)
    by_search["query_slice"] = query_slice
    by_search["contact_slice"] = contact
    by_search.to_parquet(destination / "per-search.parquet")
    slices = [("все", by_search)]
    for column in ("query_slice", "contact_slice"):
        slices.extend(by_search.groupby(column))
    summary = []
    for name, part in slices:
        means = part[list(models)].mean()
        summary.append({
            "segment": name, "searches": len(part), **means.to_dict(),
            "lexical_gain": means.E007 - means.E005,
            TEXT_EXPERIMENTS[candidate]: means[candidate] - means.E007,
        })
    table = pd.DataFrame(summary)
    table.to_csv(destination / "summary.csv", index=False)
    comparisons = [("E007", "E005"), (candidate, "E007"), (candidate, "E005")]
    paired_intervals(by_search, comparisons).to_csv(
        destination / "paired-intervals.csv", index=False
    )
    new_queries = by_search.loc[by_search["query_slice"].eq("новый запрос")]
    if not new_queries.empty:
        paired_intervals(new_queries, comparisons).to_csv(
            destination / "new-query-intervals.csv", index=False
        )
    print(f"День {day}\n{table.to_string(index=False)}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", choices=TEXT_EXPERIMENTS, default="E008")
    candidate = parser.parse_args().experiment
    experiments = Path("artifacts/experiments")
    full = experiments / candidate
    output = full / "analysis"
    if output.exists():
        raise FileExistsError(output)
    config = json.loads((full / "config.json").read_text(encoding="utf-8"))
    cache = Path(config["prepared_train"])
    with TemporaryDirectory(dir=full) as directory:
        staging = Path(directory) / "analysis"
        for split in config["splits"]:
            dest = staging / f"day-{split['validation_day']}"
            dest.mkdir(parents=True)
            analyze_day(experiments, cache, split, dest, candidate)
        staging.rename(output)


if __name__ == "__main__":
    main()
