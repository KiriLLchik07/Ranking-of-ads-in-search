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

from src.evaluation import baseline_by_search
from src.features import BASE_FEATURES, KEY_COLUMNS, build_features
from src.history_features import (
    HISTORY_COLUMNS,
    HISTORY_FEATURES,
    build_history_features,
)
from src.idf_features import IDF_COVERAGE, load_or_build_idf_coverage
from src.metric import ndcg_at_10, ndcg_by_search
from src.prepare import check_train_source
from src.repeat_features import REPEAT_FEATURES, build_past_pctr
from src.text_features import (
    EXTRA_TEXT_FEATURES, LOCAL_IDF_COVERAGE, TEXT_COLUMNS, TEXT_FEATURES,
    build_text_features,
)
from src.tfidf_features import TFIDF_FEATURE, load_or_build_tfidf


CAT_COLUMNS = ("category", "location_id")
MISSING_CATEGORY = "__missing__"


def split_for_day(config: dict, day: int) -> dict:
    for split in config["splits"]:
        if split["validation_day"] == day:
            return split
    raise ValueError(f"В конфигурации нет дня оценки {day}")


def model_parameters(config: dict, pilot: bool) -> dict:
    params = config["model_parameters"].copy()
    if pilot:
        params["iterations"] = config["pilot"]["iterations"]
    return params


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

    names = set(feature_names or ())
    ordered, features = make_rank_features(
        rows, include_history=not names.isdisjoint(HISTORY_FEATURES),
        include_text=not names.isdisjoint(TEXT_FEATURES),
        include_tfidf=TFIDF_FEATURE in names,
        include_local_idf=LOCAL_IDF_COVERAGE in names,
        extra_text_features=tuple(
            name for name in EXTRA_TEXT_FEATURES if name in names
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
        score = float(values.mean()) if not values.empty else float("nan")
        if not np.isfinite(score) or not np.isfinite(scores).all():
            raise ValueError("Некорректная метрика или прогноз модели")
        if by_search is not None:
            by_search[count] = values
        curve.append({"trees": count, "ndcg_at_10": score})

    return curve


def prepare_rank_split(
    config: dict, split: dict, pilot: bool,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Отобрать обучающие выдачи и подготовить признаки, зависящие от разбиения."""
    cache = Path(config["prepared_train"])
    check_train_source(config)
    names = set(config.get("features") or ())
    text_features = (
        *TEXT_FEATURES, *EXTRA_TEXT_FEATURES, LOCAL_IDF_COVERAGE,
        TFIDF_FEATURE, IDF_COVERAGE,
    )
    include_repeat = not names.isdisjoint(REPEAT_FEATURES)
    train, validation = load_split(
        cache, split["train_days"], split["validation_day"],
        include_history=not names.isdisjoint(HISTORY_FEATURES),
        include_text=not names.isdisjoint(text_features),
        keep_day=include_repeat,
    )
    info = {"train_rows_before_filter": len(train)}
    # Для E016 словарь строится до отбора информативных выдач.
    titles = train["title"] if IDF_COVERAGE in names and not pilot else None
    train = informative_searches(train)
    if pilot:
        setup = config["pilot"]
        seed = config["model_parameters"]["random_seed"]
        train = sample_searches(train, setup["train_searches"], seed)
        validation = sample_searches(validation, setup["validation_searches"], seed)

    if TFIDF_FEATURE in names:
        train, validation, info["tfidf"] = load_or_build_tfidf(
            train, validation, config["tfidf"]
        )
    if IDF_COVERAGE in names:
        train, validation, info["idf_coverage"] = load_or_build_idf_coverage(
            train["title"] if titles is None else titles,
            train, validation, Path(config["idf_coverage"]["cache_root"]),
        )
    if include_repeat:
        past = build_past_pctr(train, cache)
        if not past[REPEAT_FEATURES[0]].gt(0).any():
            raise ValueError("В обучающих строках нет показов с доступным прошлым контекстом")
        train = train.join(past[list(REPEAT_FEATURES)])
        validation_past = build_past_pctr(validation, cache)
        validation = validation.join(validation_past[list(REPEAT_FEATURES)])
    return train, validation, info


def fit_ranker(
    data: Pool | lgb.Dataset, params: dict,
) -> tuple[CatBoostRanker | lgb.Booster, int]:
    if isinstance(data, lgb.Dataset):
        options = params.copy()
        iterations = options.pop("iterations")
        model = lgb.train(options, data, num_boost_round=iterations)
        return model, model.current_iteration()

    model = CatBoostRanker(**params)
    model.fit(data)
    return model, model.tree_count_


def predict_prefix(
    model: CatBoostRanker | lgb.Booster, data: Pool | pd.DataFrame,
    trees: int, params: dict,
) -> np.ndarray:
    if isinstance(model, lgb.Booster):
        return model.predict(data, num_iteration=trees, num_threads=params["num_threads"])
    return model.predict(data, ntree_end=trees, thread_count=params["thread_count"])


def select_trees(
    model: CatBoostRanker | lgb.Booster,
    data: Pool | pd.DataFrame,
    evaluation: pd.DataFrame,
    baseline: pd.Series,
    params: dict,
    setup: dict,
    fitted_trees: int,
) -> tuple[int, list[dict], dict[int, pd.Series] | None]:
    """Выбрать префикс по NDCG. При равной метрике оставить меньше деревьев."""
    counts = setup.get("evaluation_trees")
    by_search = None
    if counts is None:
        period = setup["evaluation_period"]
        counts = [*range(period, fitted_trees, period), fitted_trees]
    else:
        if not counts or counts != sorted(set(counts)) or not (
            1 <= counts[0] <= counts[-1] <= fitted_trees
        ):
            raise ValueError("Некорректные размеры префиксов")
        by_search = {0: baseline}

    if isinstance(model, CatBoostRanker) and by_search is None:
        staged = model.staged_predict(
            data, eval_period=setup["evaluation_period"], thread_count=params["thread_count"]
        )
        prefixes = zip(counts, staged, strict=True)
    else:
        prefixes = (
            (count, predict_prefix(model, data, count, params)) for count in counts
        )
    curve = evaluate_prefixes(evaluation, prefixes, by_search)
    best = max(curve, key=lambda point: point["ndcg_at_10"])
    return best["trees"], curve, by_search


def save_split(
    output: Path, model: CatBoostRanker | lgb.Booster, params: dict,
    metrics: dict, predictions: pd.DataFrame, prefix_scores: dict[int, pd.Series] | None,
) -> None:
    """Опубликовать модель, параметры и прогнозы единым каталогом."""
    output.parent.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory(dir=output.parent) as temp:
        staging = Path(temp) / "result"
        staging.mkdir()
        if isinstance(model, lgb.Booster):
            model_path = staging / "model.txt"
            model.save_model(model_path, num_iteration=metrics["trees"])
            loaded_params = lgb.Booster(model_file=model_path).params
            resolved_params = loaded_params | params
        else:
            model.save_model(staging / "model.cbm")
            resolved_params = model.get_all_params() | params
        if prefix_scores is not None:
            prefix_frame = pd.DataFrame(prefix_scores).rename(columns={0: "baseline"})
            prefix_frame.columns = prefix_frame.columns.map(str)
            prefix_frame.to_parquet(staging / "prefix-ndcg-by-search.parquet")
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


def run_split(config_path: Path, validation_day: int, pilot: bool) -> None:
    config = json.loads(config_path.read_bytes())
    if config["model"] not in {"CatBoostRanker", "LightGBM LambdaRank"}:
        raise ValueError(f"Неизвестный ранжировщик: {config['model']}")
    split = split_for_day(config, validation_day)
    root = config_path.parent / "pilot" if pilot else config_path.parent
    output = root / f"day-{validation_day}"
    if output.exists():
        raise FileExistsError(output)

    params = model_parameters(config, pilot)
    setup = config["pilot"] if pilot else config
    is_selection_day = validation_day == config["selection_day"]
    if not is_selection_day:
        selected = root / f"day-{config['selection_day']}" / "metrics.json"
        params["iterations"] = json.loads(selected.read_bytes())["trees"]

    train, validation, metrics = prepare_rank_split(config, split, pilot)
    if config["model"] == "LightGBM LambdaRank":
        train_data, ordered, validation_data = make_lambdarank_data(train, validation)
    else:
        names = config.get("features")
        train_data = make_rank_pool(train, names)[1]
        ordered, validation_data = make_rank_pool(validation, names)

    keys = list(KEY_COLUMNS)
    evaluation = ordered[[*keys, "target"]]
    baseline = baseline_by_search(config, ordered, validation_day, pilot)
    baseline_score = float(baseline.mean())
    metrics.update({
        "validation_day": validation_day,
        "training_days": split["train_days"],
        "train_rows": len(train),
        "train_searches": int(train["search_id"].nunique()),
        "validation_rows": len(ordered),
        "validation_searches": int(ordered["search_id"].nunique()),
        "evaluated_searches": len(baseline),
    })
    print(f"Train: {len(train):,} rows. Validation: {len(ordered):,} rows.", flush=True)
    del train, validation, ordered

    started = perf_counter()
    model, fitted_trees = fit_ranker(train_data, params)
    metrics["training_seconds"] = perf_counter() - started
    del train_data
    trees, curve, prefix_scores = fitted_trees, [], None
    if is_selection_day:
        trees, curve, prefix_scores = select_trees(
            model, validation_data, evaluation, baseline, params, setup, fitted_trees
        )
    if isinstance(model, CatBoostRanker) and trees < fitted_trees:
        model.shrink(trees)
    scores = predict_prefix(model, validation_data, trees, params)
    score = ndcg_at_10(evaluation.assign(score=scores))
    if not np.isfinite(scores).all() or not np.isfinite(score):
        raise ValueError("Некорректная метрика или прогноз модели")
    metrics.update({
        "trees": trees,
        "fitted_iterations": fitted_trees,
        "ndcg_at_10": score,
        "baseline_ndcg_at_10": baseline_score,
        "delta_ndcg": score - baseline_score,
        "selection_curve": curve,
    })
    predictions = evaluation[keys].assign(score=scores)
    save_split(output, model, params, metrics, predictions, prefix_scores)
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
