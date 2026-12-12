"""Проверка статистики размеченных откликов из закрытых дней."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from pack_submission import CANDIDATE_KEY, align_predictions
from src.blend import blend_scores
from src.evaluation import paired_intervals
from src.metric import ndcg_by_search
from src.text_features import normalized_queries


def create_keys(rows: pd.DataFrame, mode: str) -> pd.DataFrame:
    if mode == "item":
        return rows[["item_id"]]
    query = normalized_queries(rows["query"])
    title = normalized_queries(rows["title"])
    return pd.DataFrame({"query_key": query, "title_key": title}).replace("", pd.NA)


def response_statistics(
    source: pd.DataFrame, candidates: pd.DataFrame, mode: str, prior_weight: float
) -> pd.DataFrame:
    """Вернуть число показов и сглаженный средний вес отклика по ключу."""
    history = create_keys(source, mode).assign(target=source["target"])
    keys = create_keys(candidates, mode)
    stats = history.groupby(list(keys.columns), sort=False)["target"].agg(
        impressions="size", total="sum"
    )
    prior = float(source["target"].mean())
    stats = stats.assign(
        response=(stats["total"] + prior_weight * prior) / (stats["impressions"] + prior_weight)
    ).drop(columns="total")
    values = keys.join(stats, on=list(keys.columns), validate="many_to_one")
    return values[["impressions", "response"]].fillna({"impressions": 0, "response": prior})


def rerank(scores: pd.Series, search_ids: pd.Series, response: pd.Series, weight: float) -> pd.Series:
    """Добавить историю в выдачах, где она даёт разные значения."""
    active = response.groupby(search_ids, sort=False).transform("nunique").gt(1)
    combined = blend_scores(pd.DataFrame({"baseline": scores, "response": response}),
                            search_ids, weight)
    return combined.where(active, scores)


def summarize_by_search(
    per_search: pd.DataFrame, *, seed: int = 42, bootstrap_samples: int = 1000,
) -> dict:
    summary = {}
    for label, subset in (
        ("all", per_search), ("known", per_search.loc[per_search["known"]]),
        ("new", per_search.loc[~per_search["known"]]),
    ):
        if subset.empty:
            continue
        interval = paired_intervals(
            subset, [("candidate", "baseline")],
            seed=seed, bootstrap_samples=bootstrap_samples,
        ).iloc[0]
        summary[label] = {
            "searches": len(subset), "baseline": float(subset["baseline"].mean()),
            "candidate": float(subset["candidate"].mean()), "delta": float(interval.delta),
            "lower_95": float(interval.lower_95), "upper_95": float(interval.upper_95),
        }
    return summary


def compare_split(config: dict, split: dict, baseline_root: Path, folder: Path) -> None:
    day = split["validation_day"]
    source_days = split["train_days"]
    if not source_days or max(source_days) > day - 2:
        raise ValueError("Окно разметки истории должно закрыться до дня оценки")
    cache = Path(config["prepared_train"])
    mode = config["key"]
    extra = ["query", "title"] if mode == "query_title" else []
    columns = [*CANDIDATE_KEY, *extra, "day", "target"]
    source = pd.concat(
        [pd.read_parquet(cache / f"day-{past}.parquet", columns=columns) for past in source_days],
        ignore_index=True,
    )
    rows = pd.read_parquet(cache / f"day-{day}.parquet", columns=columns)
    if (
        set(source["day"]) != set(source_days) or set(rows["day"]) != {day}
        or not set(source["search_id"]).isdisjoint(rows["search_id"])
    ):
        raise ValueError("Границы выданных данных не совпали с временным разбиением")
    stats = response_statistics(source, rows, mode, config["prior_weight"])
    matches = stats["impressions"].gt(0)
    keys = rows[CANDIDATE_KEY]
    baseline = pd.read_parquet(baseline_root / f"day-{day}/predictions.parquet")
    baseline = align_predictions(keys, baseline)["score"]
    score = rerank(baseline, rows["search_id"], stats["response"], config["history_weight"])
    per_search = pd.DataFrame({
        "baseline": ndcg_by_search(rows.assign(score=baseline)),
        "candidate": ndcg_by_search(rows.assign(score=score)),
    })
    per_search["known"] = matches.groupby(rows["search_id"], sort=False).any()
    original = json.loads((baseline_root / f"day-{day}/metrics.json").read_text(encoding="utf-8"))
    if len(per_search) != original["evaluated_searches"] or not np.isclose(
        per_search["baseline"].mean(), original["ndcg_at_10"], rtol=0, atol=1e-12
    ):
        raise ValueError("Контрольная метрика E007 не воспроизвелась")
    metrics = {
        "validation_day": day, "source_days": source_days, "source_rows": len(source),
        "candidate_rows": len(rows), "known_rows": int(matches.sum()),
        "known_row_fraction": float(matches.mean()),
        "segments": summarize_by_search(
            per_search, seed=config["seed"], bootstrap_samples=config["bootstrap_samples"]
        ),
    }
    folder.mkdir()
    keys.assign(score=score, **stats).to_parquet(folder / "predictions.parquet", index=False)
    per_search.to_parquet(folder / "ndcg-by-search.parquet")
    (folder / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    path = parser.parse_args().config
    config = json.loads(path.read_text(encoding="utf-8"))
    root = path.parent
    output = root / "evaluation"
    if output.exists():
        raise FileExistsError(output)
    baseline = root.parent / config["baseline_id"]
    with TemporaryDirectory(dir=root) as temp:
        staging = Path(temp) / "evaluation"
        staging.mkdir()
        for split in config["splits"]:
            compare_split(config, split, baseline, staging / f"day-{split['validation_day']}")
        staging.rename(output)


if __name__ == "__main__":
    main()
