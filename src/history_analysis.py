"""Сравнение версий CatBoost и проверка чувствительности к давности."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from catboost import CatBoostRanker, Pool

from pack_submission import align_predictions
from src.features import BASE_FEATURES, KEY_COLUMNS
from src.history_features import HISTORY_COLUMNS
from src.metric import ndcg_by_search
from src.train import CAT_COLUMNS, make_rank_features


EXPERIMENTS = ("E002", "E005", "E006")
HISTORY_LABELS = {0: "без истории", 1: "с историей"}


def saved_scores(
    experiments: Path, day: int, keys: pd.DataFrame
) -> pd.DataFrame:
    """Выстроить сохранённые скоры всех версий по одним ключам."""
    scores = pd.DataFrame(index=keys.index)
    for experiment in EXPERIMENTS:
        folder = experiments / experiment / f"day-{day}"
        predictions = pd.read_parquet(folder / "predictions.parquet")
        aligned = align_predictions(keys, predictions)
        scores[experiment] = aligned["score"]
    return scores


def paired_intervals(
    by_search: pd.DataFrame, comparisons: list[tuple[str, str]]
) -> pd.DataFrame:
    """Получить парные 95%-е интервалы по 1 000 выборкам выдач."""
    rng = np.random.default_rng(42)
    count = len(by_search)
    sample = rng.integers(count, size=(1000, count))
    intervals = []
    for model, baseline in comparisons:
        delta = (by_search[model] - by_search[baseline]).to_numpy()
        lower, upper = np.quantile(delta[sample].mean(axis=1), [.025, .975])
        intervals.append({
            "model": model, "baseline": baseline, "delta": delta.mean(),
            "lower_95": lower, "upper_95": upper,
        })
    return pd.DataFrame(intervals)


def compare_day(
    experiments: Path, config: dict, day: int, destination: Path
) -> None:
    keys = list(KEY_COLUMNS)
    cache = Path(config["prepared_train"])
    rows = pd.read_parquet(
        cache / f"day-{day}.parquet",
        columns=[*keys, *BASE_FEATURES, *HISTORY_COLUMNS, "target"],
    )
    ordered, features = make_rank_features(rows, include_history=True)
    evaluation = ordered[[*keys, "target"]]
    scores = saved_scores(experiments, day, ordered[keys])
    folder = experiments / "E006" / f"day-{day}"
    model = CatBoostRanker().load_model(folder / "model.cbm")
    if model.feature_names_ != config["features"]:
        raise ValueError("Признаки модели E006 расходятся с конфигурацией")
    features = features[model.feature_names_]
    categories = list(CAT_COLUMNS)
    original_pool = Pool(features, cat_features=categories)
    original = model.predict(original_pool, thread_count=8)
    np.testing.assert_allclose(original, scores.E006, rtol=0, atol=1e-12)

    shift = config["sensitivity"]
    shift_counts = []
    for scenario, columns in shift["scenarios"].items():
        updates = {
            name: (ordered[name] + shift["hours"]).astype("float32")
            for name in columns
        }
        shifted = Pool(features.assign(**updates), cat_features=categories)
        predictions = model.predict(shifted, thread_count=8)
        if not np.isfinite(predictions).all():
            raise ValueError(f"Неконечный скор после сдвига {scenario}")
        known_recency = ordered[columns].notna().any(axis=1).to_numpy()
        np.testing.assert_array_equal(
            predictions[~known_recency], original[~known_recency]
        )
        shift_counts.append({
            "scenario": scenario,
            "rows_with_shift": int(known_recency.sum()),
            "rows_with_changed_score": int((predictions != original).sum()),
        })
        scores[f"shift_{scenario}"] = predictions
        ordered[keys].assign(score=predictions).to_parquet(
            destination / f"predictions-shift-{scenario}.parquet", index=False
        )

    by_search = pd.DataFrame({
        name: ndcg_by_search(evaluation.assign(score=values))
        for name, values in scores.items()
    })
    for experiment in EXPERIMENTS:
        metrics_path = experiments / experiment / f"day-{day}" / "metrics.json"
        metrics = json.loads(metrics_path.read_text("utf-8"))
        mean = by_search[experiment].mean()
        if not np.isclose(mean, metrics["ndcg_at_10"], rtol=0, atol=1e-12):
            raise ValueError(f"Не совпала метрика {experiment} на дне {day}")
    history = ordered.groupby("search_id")["user_history_present"]
    if history.nunique(dropna=False).gt(1).any():
        raise ValueError("Признак наличия истории различается внутри выдачи")
    segments = history.first().map(HISTORY_LABELS).fillna("неизвестно")
    comparisons = [("E005", "E002"), ("E006", "E002"), ("E006", "E005")]
    comparisons.extend(
        (f"shift_{name}", "E006") for name in shift["scenarios"]
    )
    paired_intervals(by_search, comparisons).to_csv(
        destination / "paired-intervals.csv", index=False
    )
    summaries = []
    for label, ids in [("все", segments), *segments.groupby(segments)]:
        relevant = by_search.loc[by_search.index.isin(ids.index)]
        summaries.append({
            "segment": label,
            "total_searches": len(ids),
            "evaluated_searches": len(relevant),
            **relevant.mean().to_dict(),
        })
    pd.DataFrame(summaries).to_csv(destination / "summary.csv", index=False)
    pd.DataFrame(shift_counts).to_csv(
        destination / "shift-counts.csv", index=False
    )
    by_search.assign(history=segments).to_parquet(
        destination / "per-search.parquet"
    )
    table = pd.DataFrame(summaries).to_string(index=False)
    print(f"День {day}\n{table}", flush=True)


def main() -> None:
    experiments = Path("artifacts/experiments")
    full = experiments / "E006"
    output = full / "analysis"
    if output.exists():
        raise FileExistsError(output)
    config = json.loads((full / "config.json").read_text("utf-8"))
    with TemporaryDirectory(dir=full) as directory:
        staging = Path(directory) / "analysis"
        for day in (3, 2):
            destination = staging / f"day-{day}"
            destination.mkdir(parents=True)
            compare_day(experiments, config, day, destination)
        staging.rename(output)


if __name__ == "__main__":
    main()
