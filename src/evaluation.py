"""Проверка контрольных прогнозов и парное сравнение по выдачам."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from pack_submission import CANDIDATE_KEY, align_predictions
from src.metric import ndcg_by_search


def baseline_by_search(
    config: dict, rows: pd.DataFrame, day: int, pilot: bool,
) -> pd.Series:
    """Совместить прогнозы по двум ключам и пересчитать метрику контроля."""
    use_pilot = pilot and "pilot_baseline_artifacts" in config
    key = "pilot_baseline_artifacts" if use_pilot else "baseline_artifacts"
    folder = Path(config[key]) / f"day-{day}"
    saved = pd.read_parquet(folder / "predictions.parquet")
    if pilot:
        saved = saved.loc[saved["search_id"].isin(rows["search_id"])]
    aligned = align_predictions(rows[CANDIDATE_KEY], saved)
    if config["baseline_id"] == "E001" and not np.array_equal(
        aligned["score"], rows["pctr"]
    ):
        raise ValueError("Прогноз E001 не совпадает с pctr на тех же парах")

    values = ndcg_by_search(aligned.assign(target=rows["target"].to_numpy()))
    if values.empty or not np.isfinite(values).all():
        raise ValueError("Нет корректной метрики контрольной модели")
    # При отборе пилота из полного прогона состав выдач отличается.
    if not pilot or use_pilot:
        metrics = json.loads((folder / "metrics.json").read_bytes())
        if not np.isclose(values.mean(), metrics["ndcg_at_10"], rtol=0, atol=1e-12):
            raise ValueError(f"Не совпала метрика {config['baseline_id']}")
    return values


def paired_intervals(
    by_search: pd.DataFrame,
    comparisons: list[tuple[str, str]],
    *,
    seed: int = 42,
    bootstrap_samples: int = 1000,
) -> pd.DataFrame:
    """Оценить 95%-е интервалы разниц на общих выборках целых выдач."""
    count = len(by_search)
    if not count or bootstrap_samples < 1:
        raise ValueError("Для bootstrap нужны выдачи и положительное число выборок")
    rng = np.random.default_rng(seed)
    sample = rng.integers(count, size=(bootstrap_samples, count))
    intervals = []
    for model, baseline in comparisons:
        delta = (by_search[model] - by_search[baseline]).to_numpy()
        lower, upper = np.quantile(delta[sample].mean(axis=1), [.025, .975])
        intervals.append({
            "model": model, "baseline": baseline, "delta": delta.mean(),
            "lower_95": lower, "upper_95": upper,
        })
    return pd.DataFrame(intervals)
