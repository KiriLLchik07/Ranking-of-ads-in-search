"""Переобучение лексического CatBoost и сборка CSV для Stepik."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import pandas as pd
from catboost import CatBoostRanker, Pool

from pack_submission import CANDIDATE_KEY, align_predictions
from src.features import BASE_FEATURES, KEY_COLUMNS
from src.history_features import HISTORY_COLUMNS
from src.text_features import TEXT_COLUMNS
from src.train import (
    CAT_COLUMNS,
    catboost_pool,
    informative_searches,
    load_day,
    make_rank_features,
    sample_searches,
)


TRAIN_DAYS = (0, 1, 2, 3, 4)
TEST_DAYS = (8, 9, 10, 11, 12)
INPUT_COLUMNS = [*KEY_COLUMNS, *BASE_FEATURES, *HISTORY_COLUMNS, *TEXT_COLUMNS]


def refit_model(
    config: dict, output: Path, pilot: bool, seen: set[str]
) -> CatBoostRanker:
    """Обучить модель с зафиксированным числом деревьев."""
    cache = Path(config["prepared_train"])
    params = config["model_parameters"].copy()
    if pilot:
        params["iterations"] = config["pilot"]["iterations"]
    fit = output / "fit"
    if fit.exists():
        model = CatBoostRanker().load_model(fit / "model.cbm")
        if (
            model.feature_names_ != config["features"]
            or model.tree_count_ != params["iterations"]
        ):
            raise ValueError("Модель не соответствует конфигурации")
        for day in TRAIN_DAYS:
            load_day(cache, day, ["search_id"], seen)
        return model

    feature_parts = []
    label_parts = []
    day_counts = []
    for day in TRAIN_DAYS:
        rows = load_day(cache, day, [*INPUT_COLUMNS, "target"], seen)
        before_filter = len(rows)
        rows = informative_searches(rows)
        if pilot:
            rows = sample_searches(rows, 256, params["random_seed"])
        ordered, features = make_rank_features(
            rows, include_history=True, include_text=True
        )
        feature_parts.append(features[config["features"]])
        label_parts.append(ordered[["search_id", "target"]])
        day_counts.append({
            "day": day, "source_rows": before_filter, "rows": len(ordered),
            "searches": int(ordered["search_id"].nunique()),
        })
        print(f"Train day {day}: {len(ordered):,} rows", flush=True)
        del ordered, features, rows

    # Сортировка совпадает с порядком групп в разработочных прогонах.
    labels = pd.concat(label_parts, ignore_index=True)
    order = labels.sort_values("search_id", kind="stable").index
    features = pd.concat(feature_parts, ignore_index=True).iloc[order]
    del feature_parts, label_parts
    pool = catboost_pool(labels.iloc[order], features)
    del labels, features
    model = CatBoostRanker(**params)
    started = perf_counter()
    model.fit(pool)
    duration = perf_counter() - started
    if model.tree_count_ != params["iterations"]:
        raise ValueError("В модели другое число деревьев")
    with TemporaryDirectory(dir=output) as temp:
        staging = Path(temp) / "fit"
        staging.mkdir()
        model.save_model(staging / "model.cbm")
        stats = {
            "experiment_id": config["experiment_id"],
            "pilot": pilot,
            "pilot_train_searches_per_day": 256 if pilot else None,
            "training_days": day_counts,
            "training_seconds": duration,
            "model_parameters": model.get_all_params() | params,
        }
        (staging / "metrics.json").write_text(
            json.dumps(stats, indent=2) + "\n", encoding="utf-8"
        )
        staging.rename(fit)
    return model


def predict_test(
    model: CatBoostRanker, config: dict, pilot: bool, seen: set[str]
) -> pd.DataFrame:
    """Посчитать скор каждого кандидата, сохраняя целые выдачи."""
    cache = Path(config["prepared_train"]).with_name("test")
    params = config["model_parameters"]
    predictions = []
    for day in TEST_DAYS:
        rows = load_day(cache, day, INPUT_COLUMNS, seen)
        if pilot:
            rows = sample_searches(rows, 128, params["random_seed"])
        ordered, features = make_rank_features(
            rows, include_history=True, include_text=True
        )
        pool = Pool(
            features[model.feature_names_], cat_features=list(CAT_COLUMNS)
        )
        scores = model.predict(pool, thread_count=params["thread_count"])
        predictions.append(ordered[list(KEY_COLUMNS)].assign(score=scores))
        print(f"Test day {day}: {len(scores):,} scores", flush=True)
        del rows, features, pool, ordered
    return pd.concat(predictions, ignore_index=True)


def build_submission(
    config_path: Path, template: Path, output: Path, pilot: bool
) -> None:
    output.mkdir(parents=True, exist_ok=True)
    submission_path = output / "submission.csv"
    if submission_path.exists():
        raise FileExistsError(submission_path)
    raw_config = config_path.read_bytes()
    snapshot = output / "config.json"
    if snapshot.exists():
        if snapshot.read_bytes() != raw_config:
            raise ValueError("В каталоге сохранена другая конфигурация")
    else:
        with snapshot.open("xb") as file:
            file.write(raw_config)
    config = json.loads(raw_config)
    if config["model"] != "CatBoostRanker":
        raise ValueError("Ожидается конфигурация CatBoostRanker")
    seen: set[str] = set()
    model = refit_model(config, output, pilot, seen)
    predictions = predict_test(model, config, pilot, seen)
    keys = pd.read_csv(
        template, usecols=CANDIDATE_KEY,
        dtype=dict.fromkeys(CANDIDATE_KEY, "string"), keep_default_na=False,
    )
    if pilot:
        keys = keys.loc[keys["search_id"].isin(predictions["search_id"])]
    submission = align_predictions(keys, predictions)
    with TemporaryDirectory(dir=output) as temp:
        staged = Path(temp) / submission_path.name
        submission.to_csv(staged, index=False)
        staged.rename(submission_path)
    print(f"{submission_path}: {len(submission):,} pairs", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--template", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    build_submission(args.config, args.template, args.output, args.pilot)


if __name__ == "__main__":
    main()
