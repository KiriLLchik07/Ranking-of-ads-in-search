"""Смешивание процентильных рангов и оценка на разработочных днях."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from pack_submission import CANDIDATE_KEY, align_predictions
from src.evaluation import paired_intervals
from src.metric import ndcg_by_search


def blend_scores(
    scores: pd.DataFrame, search_ids: pd.Series, second_weight: float
) -> pd.Series:
    """Смешать два процентиля со средним рангом для совпадений."""
    first, second = scores.columns
    percentiles = scores.groupby(search_ids, sort=False).rank(
        method="average", pct=True, ascending=True
    )
    return (1 - second_weight) * percentiles[first] + second_weight * percentiles[second]


def evaluate(config_path: Path) -> None:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    output = config_path.parent / "evaluation"
    if output.exists():
        raise FileExistsError(output)
    first, second = config["models"]
    if (
        config["rank_method"] != "average"
        or not config["ascending"]
        or not config["percentile"]
        or config["first_weight"] + config["second_weight"] != 1
        or not 0 <= config["second_weight"] <= 1
    ):
        raise ValueError("Ожидается смесь процентилей со средним рангом и суммой весов 1")
    estimates = []
    predictions = {}
    with TemporaryDirectory(dir=config_path.parent) as temp:
        staging = Path(temp) / "evaluation"
        staging.mkdir()
        for day in config["validation_days"]:
            path = Path(config["prepared_train"]) / f"day-{day}.parquet"
            rows = pd.read_parquet(path, columns=[*CANDIDATE_KEY, "target"])
            keys = rows[CANDIDATE_KEY]
            scores = pd.DataFrame(index=rows.index)
            for model in (first, second):
                folder = config_path.parent.parent / model / f"day-{day}"
                saved = pd.read_parquet(folder / "predictions.parquet")
                scores[model] = align_predictions(keys, saved)["score"]

            scores["blend"] = blend_scores(
                scores, rows["search_id"], config["second_weight"]
            )
            by_search = pd.DataFrame(
                {
                    name: ndcg_by_search(rows.assign(score=values))
                    for name, values in scores.items()
                }
            )
            comparisons = [("blend", first), ("blend", second)]
            intervals = paired_intervals(
                by_search, comparisons, seed=config["seed"],
                bootstrap_samples=config["bootstrap_samples"],
            )
            metrics = {
                "day": day,
                "evaluated_searches": len(by_search),
                "ndcg_at_10": by_search.mean().to_dict(),
                "comparisons": intervals.to_dict(orient="records"),
            }
            estimates.append(metrics)
            predictions[day] = keys.assign(score=scores["blend"])
            folder = staging / f"day-{day}"
            folder.mkdir()
            by_search.to_parquet(folder / "ndcg-by-search.parquet")
            (folder / "metrics.json").write_text(
                json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
            )
            print(json.dumps(metrics), flush=True)

        # Оставляем прогнозы для дальнейшей работы при выигрыше в оба дня.
        keep = all(
            row["ndcg_at_10"]["blend"]
            > max(row["ndcg_at_10"][first], row["ndcg_at_10"][second])
            for row in estimates
        )
        if keep:
            for day, frame in predictions.items():
                frame.to_parquet(staging / f"day-{day}" / "predictions.parquet", index=False)
        staging.rename(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    args = parser.parse_args()
    evaluate(args.config)


if __name__ == "__main__":
    main()
