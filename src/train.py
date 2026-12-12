"""Обучение групповых ранжировщиков на дневных Parquet."""

import argparse
import json
from collections.abc import Iterable
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter, sleep

import lightgbm as lgb
import numpy as np
import pandas as pd
from catboost import CatBoostRanker, Pool

from pack_submission import align_predictions
from src.features import BASE_FEATURES, KEY_COLUMNS, build_features
from src.history_features import (
    HISTORY_COLUMNS,
    HISTORY_FEATURES,
    build_history_features,
)
from src.idf_features import IDF_COVERAGE, load_or_build_idf_coverage
from src.metric import ndcg_at_10, ndcg_by_search
from src.repeat_features import REPEAT_FEATURES, build_past_pctr
from src.text_features import (
    EXTRA_TEXT_FEATURES, LOCAL_IDF_COVERAGE, TEXT_COLUMNS, TEXT_FEATURES,
    build_text_features,
)
from src.tfidf_features import TFIDF_FEATURE, load_or_build_tfidf


CAT_COLUMNS = ("category", "location_id")
MISSING_CATEGORY = "__missing__"


def load_day(
    cache: Path, day: int, columns: list[str], seen: set[str], *, keep_day: bool = False
) -> pd.DataFrame:
    """Загрузить один день и проверить целостность выдач."""
    rows = pd.read_parquet(
        cache / f"day-{day}.parquet", columns=[*columns, "day"]
    )
    if rows.empty or not rows["day"].eq(day).fillna(False).all():
        raise ValueError(f"Некорректный состав строк для дня {day}")
    searches = set(rows["search_id"])
    if not seen.isdisjoint(searches):
        raise ValueError("Одна выдача встретилась в нескольких днях")
    seen.update(searches)
    if "target" in rows and not rows["target"].isin([0, 1, 3]).all():
        raise ValueError("Ожидаются исходные метки 0, 1 и 3")
    return rows if keep_day else rows.drop(columns="day")


def load_split(
    cache: Path,
    train_days: list[int],
    validation_day: int,
    *,
    include_history: bool = False,
    include_text: bool = False,
    keep_day: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Загрузить разбиение с пропуском дня и целыми выдачами."""

    if not train_days or max(train_days) >= validation_day - 1:
        raise ValueError("Между train и validation нужен хотя бы один день")

    frames = []
    seen = set()
    columns = [*KEY_COLUMNS, *BASE_FEATURES, "target"]
    if include_history:
        columns.extend(HISTORY_COLUMNS)
    if include_text:
        columns.extend(TEXT_COLUMNS)

    for day in [*train_days, validation_day]:
        frames.append(load_day(cache, day, columns, seen, keep_day=keep_day))

    return pd.concat(frames[:-1], ignore_index=True), frames[-1]


def informative_searches(rows: pd.DataFrame) -> pd.DataFrame:
    """Оставить целые выдачи, в которых разные веса действий."""
    labels = rows.groupby("search_id", sort=False)["target"]
    return rows.loc[labels.transform("min").ne(labels.transform("max"))]


def sample_searches(rows: pd.DataFrame, count: int, seed: int) -> pd.DataFrame:
    searches = rows["search_id"].drop_duplicates().sort_values()
    selected = searches.sample(n=min(count, len(searches)), random_state=seed)

    return rows.loc[rows["search_id"].isin(selected)]


def make_rank_features(
    rows: pd.DataFrame,
    *,
    include_history: bool = False,
    include_text: bool = False,
    include_tfidf: bool = False,
    include_local_idf: bool = False,
    extra_text_features: tuple[str, ...] = (),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Подготовить общие признаки в порядке непрерывных групп."""

    ordered = rows.sort_values("search_id", kind="stable")
    ordered = ordered.reset_index(drop=True)
    features = build_features(ordered).drop(columns=list(KEY_COLUMNS))
    if include_history:
        history = build_history_features(ordered)
        features = pd.concat([features, history], axis=1)
    if include_text or include_local_idf or extra_text_features:
        text = build_text_features(
            ordered, include_local_idf=include_local_idf,
            extra_features=extra_text_features,
        )
        features = pd.concat([features, text], axis=1)
    if include_tfidf:
        features[TFIDF_FEATURE] = ordered[TFIDF_FEATURE]

    for column in CAT_COLUMNS:
        features[column] = (
            features[column].astype("string").fillna(MISSING_CATEGORY)
        )

    numeric = features.columns.difference(CAT_COLUMNS)
    features[numeric] = features[numeric].astype("float32")
    return ordered, features


def make_rank_pool(
    rows: pd.DataFrame, feature_names: list[str] | None = None
) -> tuple[pd.DataFrame, Pool]:
    """Собрать Pool с непрерывными группами и вернуть порядок его строк."""

    include_history = not set(HISTORY_FEATURES).isdisjoint(feature_names or ())
    include_text = not set(TEXT_FEATURES).isdisjoint(feature_names or ())
    ordered, features = make_rank_features(
        rows, include_history=include_history, include_text=include_text,
        include_tfidf=TFIDF_FEATURE in (feature_names or ()),
        include_local_idf=LOCAL_IDF_COVERAGE in (feature_names or ()),
        extra_text_features=tuple(
            name for name in EXTRA_TEXT_FEATURES if name in (feature_names or ())
        ),
    )
    if feature_names is not None:
        if IDF_COVERAGE in feature_names:
            features[IDF_COVERAGE] = ordered[IDF_COVERAGE]
        for column in REPEAT_FEATURES:
            if column in feature_names:
                features[column] = ordered[column]
        features = features[feature_names]

    return ordered, catboost_pool(ordered, features)


def catboost_pool(rows: pd.DataFrame, features: pd.DataFrame) -> Pool:
    """Передать в CatBoost матрицу, метки и группы в одном порядке."""
    return Pool(
        features,
        label=rows["target"].to_numpy(dtype=np.float32),
        group_id=rows["search_id"].astype("string").tolist(),
        cat_features=[name for name in CAT_COLUMNS if name in features],
    )


def make_lambdarank_data(
    train: pd.DataFrame, validation: pd.DataFrame
) -> tuple[lgb.Dataset, pd.DataFrame, pd.DataFrame]:
    """Собрать Dataset и применить категории train к оценочным признакам."""

    train_rows, train_features = make_rank_features(train)
    validation_rows, validation_features = make_rank_features(validation)
    group_sizes = train_rows.groupby("search_id", sort=False).size()

    for column in CAT_COLUMNS:
        train_features[column] = train_features[column].astype("category")
        dtype = train_features[column].dtype
        values = validation_features[column]
        validation_features[column] = values.where(
            values.isin(dtype.categories)
        ).astype(dtype)

    dataset = lgb.Dataset(
        train_features,
        label=train_rows["target"].to_numpy(dtype=np.int32),
        group=group_sizes.to_numpy(dtype=np.int32),
        categorical_feature=list(CAT_COLUMNS),
    )

    return dataset, validation_rows, validation_features


def evaluate_prefixes(
    rows: pd.DataFrame, predictions: Iterable[tuple[int, np.ndarray]],
    by_search: dict[int, pd.Series] | None = None,
) -> list[dict]:
    """Проверить несколько префиксов модели по официальной метрике."""

    curve = []
    for count, scores in predictions:
        values = ndcg_by_search(rows.assign(score=scores))
        score = float(values.mean())
        if not np.isfinite(score) or not np.isfinite(scores).all():
            raise ValueError("Некорректная метрика или прогноз модели")
        if by_search is not None:
            by_search[count] = values
        curve.append({"trees": count, "ndcg_at_10": score})

    return curve


def run_split(config_path: Path, validation_day: int, pilot: bool) -> None:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    model_name = config["model"]

    if model_name not in {"CatBoostRanker", "LightGBM LambdaRank"}:
        raise ValueError(f"Неизвестный ранжировщик: {model_name}")
    
    use_lightgbm = model_name == "LightGBM LambdaRank"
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
    feature_names = config.get("features")
    include_history = not use_lightgbm and not set(HISTORY_FEATURES).isdisjoint(
        feature_names or ()
    )
    include_text = not use_lightgbm and not set(TEXT_FEATURES).isdisjoint(
        feature_names or ()
    )
    include_tfidf = not use_lightgbm and TFIDF_FEATURE in (feature_names or ())
    include_idf = not use_lightgbm and IDF_COVERAGE in (feature_names or ())
    include_repeat = not use_lightgbm and not set(REPEAT_FEATURES).isdisjoint(feature_names or ())
    train, validation = load_split(
        train_cache, train_days, validation_day,
        include_history=include_history,
        keep_day=include_repeat,
        include_text=(
            include_text or include_tfidf or include_idf
            or LOCAL_IDF_COVERAGE in (feature_names or ())
            or not set(EXTRA_TEXT_FEATURES).isdisjoint(feature_names or ())
        ),
    )

    # В выдаче с одинаковыми метками перестановка не меняет качество порядка.
    # Отбор касается только train и сохраняет все строки оставшихся выдач.
    train_rows_before_filter = len(train)
    idf_titles = train["title"] if include_idf and not pilot else None
    train = informative_searches(train)
    params = config["model_parameters"].copy()

    if pilot:
        setup = config["pilot"]
        seed = params["random_seed"]
        train = sample_searches(train, setup["train_searches"], seed)
        validation = sample_searches(
            validation, setup["validation_searches"], seed
        )
        params["iterations"] = setup["iterations"]

    if include_tfidf:
        train, validation, tfidf_info = load_or_build_tfidf(
            train, validation, config["tfidf"]
        )
        print(f"TF-IDF: {tfidf_info}", flush=True)

    if include_idf:
        train, validation, idf_info = load_or_build_idf_coverage(
            train["title"] if idf_titles is None else idf_titles,
            train, validation, Path(config["idf_coverage"]["cache_root"]),
        )
        del idf_titles
        print(f"IDF: {idf_info}", flush=True)

    if include_repeat:
        train_repeat = build_past_pctr(train, train_cache)
        if not train_repeat[REPEAT_FEATURES[0]].gt(0).any():
            raise ValueError("В обучающих строках нет показов с доступным прошлым контекстом")
        train = train.join(train_repeat[list(REPEAT_FEATURES)])
        validation = validation.join(build_past_pctr(validation, train_cache)[list(REPEAT_FEATURES)])

    if validation_day != config["selection_day"]:
        selected = root / f"day-{config['selection_day']}" / "metrics.json"
        selection = json.loads(selected.read_text(encoding="utf-8"))
        params["iterations"] = selection["trees"]

    if use_lightgbm:
        train_data, ordered, validation_data = make_lambdarank_data(
            train, validation
        )
    else:
        _, train_data = make_rank_pool(train, feature_names)
        ordered, validation_data = make_rank_pool(validation, feature_names)
    keys = list(KEY_COLUMNS)
    evaluation = ordered[[*keys, "target"]]
    baseline_root = Path(config["baseline_artifacts"])
    if pilot and "pilot_baseline_artifacts" in config:
        baseline_root = Path(config["pilot_baseline_artifacts"])
    baseline = pd.read_parquet(
        baseline_root / f"day-{validation_day}" / "predictions.parquet"
    )

    if pilot:
        selected_searches = baseline["search_id"].isin(ordered["search_id"])
        baseline = baseline.loc[selected_searches]
    baseline = align_predictions(ordered[keys], baseline)

    if config["baseline_id"] == "E001" and not np.array_equal(
        baseline["score"], ordered["pctr"]
    ):
        raise ValueError("Прогноз E001 не совпадает с pctr на тех же парах")

    baseline_score = ndcg_at_10(evaluation.assign(score=baseline["score"]))

    print(
        f"Train: {len(train):,} rows. Validation: {len(ordered):,} rows.",
        flush=True,
    )

    started = perf_counter()
    if use_lightgbm:
        lgb_params = params.copy()
        iterations = lgb_params.pop("iterations")
        num_threads = lgb_params["num_threads"]
        model = lgb.train(lgb_params, train_data, num_boost_round=iterations)
        fitted_trees = model.current_iteration()
    else:
        model = CatBoostRanker(**params)
        model.fit(train_data)
        fitted_trees = model.tree_count_
    training_seconds = perf_counter() - started
    del train_data

    trees = fitted_trees
    curve = []
    prefix_scores = None

    if validation_day == config["selection_day"]:
        selection_setup = config["pilot"] if pilot else config
        counts = selection_setup.get("evaluation_trees")
        if counts is None:
            period = selection_setup["evaluation_period"]
            counts = [*range(period, fitted_trees, period), fitted_trees]
        else:
            if counts != sorted(set(counts)) or not counts or not (
                1 <= counts[0] <= counts[-1] <= fitted_trees
            ):
                raise ValueError("Некорректные размеры префиксов")
            prefix_scores = {0: ndcg_by_search(evaluation.assign(score=baseline["score"]))}
        if use_lightgbm:
            prefixes = (
                (
                    count,
                    model.predict(
                        validation_data,
                        num_iteration=count,
                        num_threads=num_threads,
                    ),
                )
                for count in counts
            )
        elif prefix_scores is not None:
            prefixes = (
                (
                    count,
                    model.predict(
                        validation_data, ntree_end=count,
                        thread_count=params["thread_count"],
                    ),
                )
                for count in counts
            )
        else:
            staged = model.staged_predict(
                validation_data,
                eval_period=period,
                thread_count=params["thread_count"],
            )
            prefixes = zip(counts, staged, strict=True)
        curve = evaluate_prefixes(evaluation, prefixes, prefix_scores)
        # При равной метрике оставляем меньшее число деревьев.
        trees = max(curve, key=lambda point: point["ndcg_at_10"])["trees"]

    if use_lightgbm:
        scores = model.predict(
            validation_data, num_iteration=trees, num_threads=num_threads
        )
    else:
        if trees < fitted_trees:
            model.shrink(trees)
        scores = model.predict(
            validation_data, thread_count=params["thread_count"]
        )
    score = ndcg_at_10(evaluation.assign(score=scores))

    if not np.isfinite(scores).all() or not np.isfinite(score):
        raise ValueError("Некорректная метрика или прогноз модели")
    if not np.isfinite(baseline_score):
        raise ValueError(f"Некорректная метрика {config['baseline_id']}")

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
        "trees": trees,
        "fitted_iterations": fitted_trees,
        "ndcg_at_10": score,
        "baseline_ndcg_at_10": baseline_score,
        "delta_ndcg": score - baseline_score,
        "training_seconds": training_seconds,
        "selection_curve": curve,
    }
    if include_tfidf:
        metrics["tfidf"] = tfidf_info
    if include_idf:
        metrics["idf_coverage"] = idf_info

    output.parent.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory(dir=output.parent) as temp:
        staging = Path(temp) / "result"
        staging.mkdir()
        if use_lightgbm:
            model_path = staging / "model.txt"
            model.save_model(model_path, num_iteration=trees)
            loaded_params = lgb.Booster(model_file=model_path).params
            resolved_params = loaded_params | params
        else:
            model.save_model(staging / "model.cbm")
            resolved_params = model.get_all_params() | params
        if prefix_scores is not None:
            prefix_frame = pd.DataFrame(prefix_scores).rename(columns={0: "baseline"})
            prefix_frame.columns = prefix_frame.columns.map(str)
            prefix_frame.to_parquet(staging / "prefix-ndcg-by-search.parquet")
        predictions = ordered[keys].assign(score=scores)
        predictions.to_parquet(staging / "predictions.parquet", index=False)
        for name, value in (("metrics", metrics), ("config", resolved_params)):
            (staging / f"{name}.json").write_text(
                json.dumps(value, indent=2) + "\n", encoding="utf-8"
            )
        # Windows может кратко блокировать каталог сразу после записи модели.
        for attempt in range(5):
            try:
                staging.rename(output)
                break
            except PermissionError as error:
                if getattr(error, "winerror", None) not in (5, 32, 33) or attempt == 4:
                    raise
                sleep(0.25 * (attempt + 1))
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
