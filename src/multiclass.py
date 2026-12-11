"""CatBoost MultiClass для ранжирования по ожидаемой ценности действия."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool

from pack_submission import align_predictions
from src.features import BASE_FEATURES, KEY_COLUMNS
from src.history_analysis import paired_intervals
from src.history_features import HISTORY_COLUMNS
from src.metric import ndcg_by_search
from src.text_features import TEXT_COLUMNS
from src.train import (
    CAT_COLUMNS,
    load_day,
    load_split,
    make_rank_features,
    sample_searches,
)


KEYS = list(KEY_COLUMNS)
LABEL_COLUMNS = [*KEYS, "target"]
INPUT_COLUMNS = [
    *LABEL_COLUMNS, *BASE_FEATURES, *HISTORY_COLUMNS, *TEXT_COLUMNS
]


def expected_action_score(
    probabilities: np.ndarray, classes: np.ndarray
) -> np.ndarray:
    """Взвесить вероятности по именам классов CatBoost."""
    indices = {label: index for index, label in enumerate(classes)}
    if set(indices) != {0, 1, 3}:
        raise ValueError("Ожидаются классы 0, 1 и 3")
    return probabilities[:, indices[1]] + 3 * probabilities[:, indices[3]]


def prepare_features(rows: pd.DataFrame, names: list[str]) -> pd.DataFrame:
    """Рассчитать тот же набор признаков, что у E007."""
    ordered, features = make_rank_features(
        rows, include_history=True, include_text=True
    )
    return pd.concat([ordered[LABEL_COLUMNS], features[names]], axis=1)


def prepare_day(
    cache: Path, day: int, names: list[str], output: Path, seen: set[str]
) -> pd.DataFrame:
    """Кэшировать дневную матрицу с привязкой к исходнику и коду признаков."""
    source = cache / f"day-{day}.parquet"
    with source.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256")
    digest.update(json.dumps(names).encode())
    sources = (
        "features.py", "history_features.py", "text_features.py", "train.py"
    )
    for name in sources:
        digest.update(Path(__file__).with_name(name).read_bytes())
    path = output / f"day-{day}-{digest.hexdigest()}.parquet"
    if path.exists():
        raw = load_day(cache, day, LABEL_COLUMNS, seen)
        prepared = pd.read_parquet(path, columns=[*LABEL_COLUMNS, *names])
        if not raw[LABEL_COLUMNS].sort_values(
            "search_id", kind="stable", ignore_index=True
        ).equals(prepared[LABEL_COLUMNS]):
            raise ValueError("Ключи или метки кэша признаков изменились")
        print(f"Day {day}: reused {len(prepared):,} cached rows", flush=True)
        return prepared

    rows = load_day(cache, day, INPUT_COLUMNS, seen)
    prepared = prepare_features(rows, names)
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as temp:
        staged = Path(temp) / "features.parquet"
        prepared.to_parquet(staged, index=False)
        staged.rename(path)
    print(f"Day {day}: prepared {len(prepared):,} rows", flush=True)
    return prepared


def prepare_split(
    config: dict, days: list[int], day: int, pilot: bool
) -> tuple[pd.DataFrame, pd.DataFrame]:
    cache = Path(config["prepared_train"])
    names = config["features"]
    if pilot:
        train, validation = load_split(
            cache, days, day, include_history=True, include_text=True
        )
        seed = config["model_parameters"]["random_seed"]
        settings = config["pilot"]
        train = sample_searches(train, settings["train_searches"], seed)
        validation = sample_searches(
            validation, settings["validation_searches"], seed
        )
        return (
            prepare_features(train, names), prepare_features(validation, names)
        )

    if not days or max(days) >= day - 1:
        raise ValueError("Между train и validation нужен хотя бы один день")
    seen: set[str] = set()
    output = Path(config["feature_cache"])
    train_days = [prepare_day(cache, d, names, output, seen) for d in days]
    train = pd.concat(train_days, ignore_index=True)
    del train_days
    train = train.sort_values("search_id", kind="stable", ignore_index=True)
    validation = prepare_day(cache, day, names, output, seen)
    return train, validation


def run_split(config_path: Path, day: int, pilot: bool) -> None:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    split = next(
        item for item in config["splits"] if item["validation_day"] == day
    )
    root = config_path.parent / "pilot" if pilot else config_path.parent
    output = root / f"day-{day}"
    if output.exists():
        raise FileExistsError(output)
    names = config["features"]
    train, validation = prepare_split(config, split["train_days"], day, pilot)
    baseline_root = Path(config["baseline_artifacts"])
    if pilot:
        baseline_root = Path(config["pilot_baseline_artifacts"])
    baseline_path = baseline_root / f"day-{day}" / "predictions.parquet"
    baseline = pd.read_parquet(baseline_path)
    if pilot:
        baseline = baseline.loc[baseline.search_id.isin(validation.search_id)]
    evaluation = validation[LABEL_COLUMNS]
    aligned = align_predictions(evaluation[KEYS], baseline)
    baseline_values = ndcg_by_search(evaluation.assign(score=aligned.score))
    baseline_metrics = json.loads(
        baseline_path.with_name("metrics.json").read_text(encoding="utf-8")
    )
    baseline_score = baseline_values.mean()
    stored_score = baseline_metrics["ndcg_at_10"]
    if not np.isclose(baseline_score, stored_score, rtol=0, atol=1e-12):
        raise ValueError("Метрика сохранённого E007 не совпала")

    params = config["model_parameters"].copy()
    if pilot:
        params["iterations"] = config["pilot"]["iterations"]
    train_rows = len(train)
    train_searches = train.groupby("search_id", sort=False).target.max()
    zero_searches = int(train_searches.eq(0).sum())
    if zero_searches == 0:
        raise ValueError("В train отсутствуют выдачи без действий")
    label_counts = {
        str(label): int(count)
        for label, count in train.target.value_counts().items()
    }
    print(
        f"Train: {train_rows:,} rows, "
        f"{zero_searches:,} searches without actions",
        flush=True,
    )

    train_pool = Pool(
        train[names], label=train.target.to_numpy(dtype=np.int32),
        cat_features=list(CAT_COLUMNS),
    )
    del train
    model = CatBoostClassifier(**params)
    started = perf_counter()
    model.fit(train_pool)
    seconds = perf_counter() - started
    del train_pool
    validation_pool = Pool(validation[names], cat_features=list(CAT_COLUMNS))
    probabilities = model.predict_proba(
        validation_pool, thread_count=params["thread_count"]
    )
    scores = expected_action_score(probabilities, model.classes_)
    if model.tree_count_ != params["iterations"]:
        raise ValueError("Некорректное число деревьев")
    if not np.isfinite(scores).all():
        raise ValueError("Некорректный скор")
    values = ndcg_by_search(evaluation.assign(score=scores))
    experiment, baseline_id = config["experiment_id"], config["baseline_id"]
    paired = pd.DataFrame({experiment: values, baseline_id: baseline_values})
    interval = paired_intervals(paired, [(experiment, baseline_id)]).iloc[0]
    metrics = {
        "validation_day": day, "training_days": split["train_days"],
        "train_rows": train_rows, "train_searches": len(train_searches),
        "train_searches_without_actions": zero_searches,
        "train_label_counts": label_counts,
        "validation_rows": len(validation), "evaluated_searches": len(values),
        "trees": model.tree_count_, "classes": model.classes_.tolist(),
        "ndcg_at_10": float(values.mean()),
        "baseline_ndcg_at_10": float(baseline_values.mean()),
        "delta_ndcg": float(interval.delta),
        "paired_95_ci": [float(interval.lower_95), float(interval.upper_95)],
        "training_seconds": seconds,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        staging = Path(temp) / "result"
        staging.mkdir()
        model.save_model(staging / "model.cbm")
        predictions = evaluation[KEYS].assign(score=scores)
        predictions.to_parquet(staging / "predictions.parquet", index=False)
        paired.to_parquet(staging / "ndcg-by-search.parquet")
        resolved = model.get_all_params() | params
        for name, value in (("metrics", metrics), ("config", resolved)):
            (staging / f"{name}.json").write_text(
                json.dumps(value, indent=2) + "\n", encoding="utf-8"
            )
        staging.rename(output)
    print(json.dumps(metrics), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--validation-day", type=int, required=True)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    run_split(args.config, args.validation_day, args.pilot)


if __name__ == "__main__":
    main()
