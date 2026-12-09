"""Обучение CatBoostRanker на дневных Parquet."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd
from catboost import CatBoostRanker, Pool

from pack_submission import align_predictions
from src.features import BASE_FEATURES, KEY_COLUMNS, build_features
from src.metric import ndcg_at_10


CAT_COLUMNS = ("category", "location_id")
MISSING_CATEGORY = "__missing__"


def load_split(
    cache: Path, train_days: list[int], validation_day: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Загрузить разбиение с пропуском дня и целыми выдачами."""

    if not train_days or max(train_days) >= validation_day - 1:
        raise ValueError("Между train и validation нужен хотя бы один день")
    
    frames = []
    seen = set()
    columns = [*KEY_COLUMNS, *BASE_FEATURES, "target", "day"]

    for day in [*train_days, validation_day]:
        rows = pd.read_parquet(cache / f"day-{day}.parquet", columns=columns)
        if rows.empty or not rows["day"].eq(day).fillna(False).all():
            raise ValueError(f"Некорректный состав строк для дня {day}")
        searches = set(rows["search_id"])
        if not seen.isdisjoint(searches):
            raise ValueError("Одна выдача встретилась в нескольких днях")
        seen.update(searches)
        if not rows["target"].isin([0, 1, 3]).all():
            raise ValueError("Ожидаются исходные метки 0, 1 и 3")
        frames.append(rows.drop(columns="day"))

    return pd.concat(frames[:-1], ignore_index=True), frames[-1]


def sample_searches(rows: pd.DataFrame, count: int, seed: int) -> pd.DataFrame:
    searches = rows["search_id"].drop_duplicates().sort_values()
    selected = searches.sample(n=min(count, len(searches)), random_state=seed)

    return rows.loc[rows["search_id"].isin(selected)]


def make_rank_pool(rows: pd.DataFrame) -> tuple[pd.DataFrame, Pool]:
    """Собрать Pool с непрерывными группами и вернуть порядок его строк."""

    ordered = rows.sort_values("search_id", kind="stable")
    ordered = ordered.reset_index(drop=True)
    features = build_features(ordered).drop(columns=list(KEY_COLUMNS))

    for column in CAT_COLUMNS:
        features[column] = (
            features[column].astype("string").fillna(MISSING_CATEGORY)
        )

    numeric = features.columns.difference(CAT_COLUMNS)
    features[numeric] = features[numeric].astype("float32")

    pool = Pool(
        features,
        label=ordered["target"].to_numpy(dtype=np.float32),
        group_id=ordered["search_id"].astype("string").tolist(),
        cat_features=list(CAT_COLUMNS),
    )

    return ordered, pool


def choose_trees(
    model: CatBoostRanker,
    pool: Pool,
    rows: pd.DataFrame,
    period: int,
    threads: int,
) -> list[dict]:
    """Проверить несколько префиксов модели по официальной метрике."""

    iterations = model.tree_count_
    counts = [*range(period, iterations, period), iterations]
    curve = []
    predictions = model.staged_predict(
        pool, eval_period=period, thread_count=threads
    )
    for count, scores in zip(counts, predictions, strict=True):
        score = ndcg_at_10(rows.assign(score=scores))
        if not np.isfinite(score) or not np.isfinite(scores).all():
            raise ValueError("Некорректная метрика или прогноз модели")
        curve.append({"trees": count, "ndcg_at_10": score})
    return curve


def run_split(config_path: Path, validation_day: int, pilot: bool) -> None:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    split = next(
        part for part in config["splits"]
        if part["validation_day"] == validation_day
    )

    root = config_path.parent / "pilot" if pilot else config_path.parent
    output = root / f"day-{validation_day}"
    if output.exists():
        raise FileExistsError(output)
    
    train_days = split["train_days"]
    train_cache = Path(config["prepared_train"])
    train, validation = load_split(train_cache, train_days, validation_day)

    # В выдаче с одинаковыми метками перестановка не меняет качество порядка.
    # Отбор касается только train и сохраняет все строки оставшихся выдач.
    train_rows_before_filter = len(train)
    labels = train.groupby("search_id", sort=False)["target"]
    train = train.loc[labels.transform("min").ne(labels.transform("max"))]
    params = config["model_parameters"].copy()

    if pilot:
        setup = config["pilot"]
        seed = params["random_seed"]
        train = sample_searches(train, setup["train_searches"], seed)
        validation = sample_searches(
            validation, setup["validation_searches"], seed
        )
        params["iterations"] = setup["iterations"]

    if validation_day != config["selection_day"]:
        selected = root / f"day-{config['selection_day']}" / "metrics.json"
        selection = json.loads(selected.read_text(encoding="utf-8"))
        params["iterations"] = selection["trees"]

    _, train_pool = make_rank_pool(train)
    ordered, validation_pool = make_rank_pool(validation)
    keys = list(KEY_COLUMNS)
    evaluation = ordered[[*keys, "target"]]
    baseline_root = Path(config["baseline_artifacts"])
    baseline = pd.read_parquet(
        baseline_root / f"day-{validation_day}" / "predictions.parquet"
    )

    if pilot:
        selected_searches = baseline["search_id"].isin(ordered["search_id"])
        baseline = baseline.loc[selected_searches]
    baseline = align_predictions(ordered[keys], baseline)

    if not np.array_equal(baseline["score"], ordered["pctr"]):
        raise ValueError("Прогноз E001 не совпадает с pctr на тех же парах")
    
    baseline_score = ndcg_at_10(evaluation.assign(score=baseline["score"]))

    print(
        f"Train: {len(train):,} rows. Validation: {len(ordered):,} rows.",
        flush=True,
    )

    model = CatBoostRanker(**params)
    started = perf_counter()
    model.fit(train_pool)
    training_seconds = perf_counter() - started
    del train_pool

    threads = params["thread_count"]
    curve = []

    if validation_day == config["selection_day"]:
        selection_setup = config["pilot"] if pilot else config
        period = selection_setup["evaluation_period"]
        curve = choose_trees(
            model, validation_pool, evaluation, period, threads
        )
        # При равной метрике оставляем меньшее число деревьев.
        best = max(curve, key=lambda point: point["ndcg_at_10"])
        model.shrink(best["trees"])

    scores = model.predict(validation_pool, thread_count=threads)
    score = ndcg_at_10(evaluation.assign(score=scores))
    
    if not np.isfinite(scores).all() or not np.isfinite(score):
        raise ValueError("Некорректная метрика или прогноз модели")
    if not np.isfinite(baseline_score):
        raise ValueError("Некорректная метрика E001")

    positive = ordered["target"].gt(0)
    evaluated_searches = ordered.loc[positive, "search_id"].nunique()
    metrics = {
        "validation_day": validation_day,
        "training_days": train_days,
        "train_rows_before_filter": train_rows_before_filter,
        "train_rows": len(train),
        "train_searches": int(train["search_id"].nunique()),
        "validation_rows": len(ordered),
        "validation_searches": int(ordered["search_id"].nunique()),
        "evaluated_searches": int(evaluated_searches),
        "trees": model.tree_count_,
        "fitted_iterations": params["iterations"],
        "ndcg_at_10": score,
        "baseline_ndcg_at_10": baseline_score,
        "delta_ndcg": score - baseline_score,
        "training_seconds": training_seconds,
        "selection_curve": curve,
    }

    output.parent.mkdir(parents=True, exist_ok=True)
    
    with TemporaryDirectory(dir=output.parent) as temp:
        staging = Path(temp) / "result"
        staging.mkdir()
        model.save_model(staging / "model.cbm")
        predictions = ordered[keys].assign(score=scores)
        predictions.to_parquet(staging / "predictions.parquet", index=False)
        resolved_params = model.get_all_params() | params
        for name, value in (("metrics", metrics), ("config", resolved_params)):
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
