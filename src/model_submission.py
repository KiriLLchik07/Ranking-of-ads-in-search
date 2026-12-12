"""Обучение ранжировщика, прогнозы и упаковка ответа для Stepik."""

import argparse
import json
import subprocess
import sys
from collections.abc import Iterator
from math import isclose
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import joblib
import pandas as pd
from catboost import CatBoostRanker, Pool
from sklearn.feature_extraction.text import TfidfVectorizer

from pack_submission import CANDIDATE_KEY, align_predictions
from src.features import BASE_FEATURES, KEY_COLUMNS
from src.history_features import HISTORY_COLUMNS
from src.prepare import check_train_source, file_sha256
from src.text_features import LOCAL_IDF_COVERAGE, TEXT_COLUMNS
from src.tfidf_features import TFIDF_FEATURE, fit_tfidf_vocabulary, score_tfidf
from src.train import (
    CAT_COLUMNS,
    catboost_pool,
    informative_searches,
    load_day,
    make_rank_features,
    model_parameters,
    sample_searches,
)


TRAIN_DAYS = (0, 1, 2, 3, 4)
TEST_DAYS = (8, 9, 10, 11, 12)
INPUT_COLUMNS = [*KEY_COLUMNS, *BASE_FEATURES, *HISTORY_COLUMNS, *TEXT_COLUMNS]
SUBMISSIONS = Path("artifacts/submissions")
ACCEPTED_RUNS = {"E007": "E007", "E026": "E026-stepik"}

# До добавления хеша в fit/metrics.json сохранились два полных прогона и пилот.
# Копия принятой модели для повторного инференса содержит только model.cbm.
E007_FULL_HASHES = {
    "2313b724f8774be3afd187875557827d73408eda511677c803c8856772000e80",
    "240e09ddcf8ec5118346e076425c04263dec78992795df5477ae4adb1707375e",
}
E007_PILOT_HASH = "6c0e699a57d0913061e3e9ea25aa7095823e53b3615c31e4331f6897a4533acb"


def load_fitted_model(fit: Path, config: dict, pilot: bool) -> CatBoostRanker:
    """Проверить происхождение модели до расчёта прогнозов."""
    path = fit / "model.cbm"
    digest = file_sha256(path)
    metrics = fit / "metrics.json"
    stats = json.loads(metrics.read_bytes()) if metrics.exists() else {}
    if stats:
        days = tuple(entry["day"] for entry in stats.get("training_days", []))
        if (
            stats.get("experiment_id") != config["experiment_id"]
            or stats.get("pilot") != pilot
            or days != TRAIN_DAYS
        ):
            raise ValueError("Не совпадают эксперимент, режим или дни обучения")

    if "model_sha256" in stats:
        verified = digest == stats["model_sha256"]
    else:
        known = {E007_PILOT_HASH} if pilot else E007_FULL_HASHES
        verified = config["experiment_id"] == "E007" and digest in known
    if not verified:
        raise ValueError("Не удалось подтвердить SHA-256 сохранённой модели")

    model = CatBoostRanker().load_model(path)
    params = model_parameters(config, pilot)
    actual = model.get_params()
    # CatBoost округляет шаг обучения при сохранении параметров в CBM.
    actual_rate = actual.get("learning_rate")
    expected_rate = params.get("learning_rate")
    if actual_rate is not None and expected_rate is not None and isclose(
        actual_rate, expected_rate, rel_tol=1e-9,
    ):
        actual["learning_rate"] = expected_rate
    if (
        model.feature_names_ != config["features"]
        or model.tree_count_ != params["iterations"]
        or any(actual.get(key) != value for key, value in params.items())
    ):
        raise ValueError("Модель не соответствует конфигурации")
    return model


def training_subset(rows: pd.DataFrame, pilot: bool, seed: int) -> pd.DataFrame:
    rows = informative_searches(rows)
    return sample_searches(rows, 256, seed) if pilot else rows


def training_titles(cache: Path, pilot: bool, seed: int) -> Iterator[pd.Series]:
    """Читать заголовки только из выдач, на которых обучается ранжировщик."""
    seen: set[str] = set()
    for day in TRAIN_DAYS:
        rows = load_day(cache, day, ["search_id", "title", "target"], seen)
        yield training_subset(rows, pilot, seed)["title"]


def submission_features(
    rows: pd.DataFrame, config: dict, vectorizer: TfidfVectorizer | None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if vectorizer is not None:
        scores, _ = score_tfidf(rows, vectorizer, config["tfidf"]["batch_size"])
        rows = rows.assign(**{TFIDF_FEATURE: scores})
    return make_rank_features(
        rows,
        include_history=True,
        include_text=True,
        include_tfidf=vectorizer is not None,
        include_local_idf=LOCAL_IDF_COVERAGE in config["features"],
    )


def refit_model(
    config: dict, output: Path, pilot: bool, seen: set[str], *,
    saved_fit: Path | None = None,
) -> CatBoostRanker:
    """Обучить модель с зафиксированным числом деревьев."""
    cache = Path(config["prepared_train"])
    fit = output / "fit"
    if saved_fit is not None or fit.exists():
        model = load_fitted_model(saved_fit if saved_fit is not None else fit, config, pilot)
        for day in TRAIN_DAYS:
            load_day(cache, day, ["search_id"], seen)
        return model

    params = model_parameters(config, pilot)
    vectorizer = None
    tfidf_info = None
    if TFIDF_FEATURE in config["features"]:
        settings = config["tfidf"]
        started = perf_counter()
        vectorizer, tfidf_info = fit_tfidf_vocabulary(
            training_titles(cache, pilot, params["random_seed"]),
            settings["vectorizer"], settings.get("max_fit_titles"), settings["random_seed"],
        )
        tfidf_info["fit_seconds"] = perf_counter() - started
        print(f"TF-IDF: {tfidf_info}", flush=True)

    feature_parts = []
    label_parts = []
    day_counts = []
    for day in TRAIN_DAYS:
        rows = load_day(cache, day, [*INPUT_COLUMNS, "target"], seen)
        before_filter = len(rows)
        rows = training_subset(rows, pilot, params["random_seed"])
        ordered, features = submission_features(rows, config, vectorizer)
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
            "model_sha256": file_sha256(staging / "model.cbm"),
            "pilot": pilot,
            "pilot_train_searches_per_day": 256 if pilot else None,
            "training_days": day_counts,
            "training_seconds": duration,
            "model_parameters": model.get_all_params() | params,
        }
        if vectorizer is not None:
            path = staging / "vectorizer.joblib"
            joblib.dump(vectorizer, path, compress=1)
            stats["tfidf"] = tfidf_info | {"sha256": file_sha256(path)}
        (staging / "metrics.json").write_text(
            json.dumps(stats, indent=2) + "\n", encoding="utf-8"
        )
        staging.rename(fit)
    return model


def predict_test(
    model: CatBoostRanker, config: dict, pilot: bool, seen: set[str], *,
    vectorizer: TfidfVectorizer | None = None,
) -> pd.DataFrame:
    """Посчитать скор каждого кандидата, сохраняя целые выдачи."""
    cache = Path(config["prepared_train"]).with_name("test")
    if TFIDF_FEATURE in model.feature_names_ and vectorizer is None:
        raise ValueError("Для прогноза нужна обученная модель TF-IDF")
    params = config["model_parameters"]
    predictions = []
    for day in TEST_DAYS:
        rows = load_day(cache, day, INPUT_COLUMNS, seen)
        if pilot:
            rows = sample_searches(rows, 128, params["random_seed"])
        ordered, features = submission_features(rows, config, vectorizer)
        pool = Pool(
            features[model.feature_names_], cat_features=list(CAT_COLUMNS)
        )
        scores = model.predict(pool, thread_count=params["thread_count"])
        predictions.append(ordered[list(KEY_COLUMNS)].assign(score=scores))
        print(f"Test day {day}: {len(scores):,} scores", flush=True)
        del rows, features, pool, ordered
    return pd.concat(predictions, ignore_index=True)


def build_submission(
    config_path: Path, template: Path, output: Path, pilot: bool, *,
    saved_fit: Path | None = None,
) -> None:
    raw_config = config_path.read_bytes()
    config = json.loads(raw_config)
    if config["model"] != "CatBoostRanker":
        raise ValueError("Ожидается конфигурация CatBoostRanker")
    check_train_source(config)
    output.mkdir(parents=True, exist_ok=True)
    submission_path = output / "submission.csv"
    if submission_path.exists():
        raise FileExistsError(submission_path)
    snapshot = output / "config.json"
    if snapshot.exists():
        if snapshot.read_bytes() != raw_config:
            raise ValueError("В каталоге сохранена другая конфигурация")
    else:
        with snapshot.open("xb") as file:
            file.write(raw_config)
    seen: set[str] = set()
    model = refit_model(config, output, pilot, seen, saved_fit=saved_fit)
    vectorizer = None
    if TFIDF_FEATURE in config["features"]:
        fit = saved_fit if saved_fit is not None else output / "fit"
        stats = json.loads((fit / "metrics.json").read_bytes())
        path = fit / "vectorizer.joblib"
        if file_sha256(path) != stats["tfidf"]["sha256"]:
            raise ValueError("SHA-256 словаря TF-IDF не совпадает с метриками обучения")
        vectorizer = joblib.load(path)
    predictions = predict_test(model, config, pilot, seen, vectorizer=vectorizer)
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
    parser.add_argument(
        "config", type=Path, nargs="?", default=Path("configs/catboost_history_lexical.json")
    )
    parser.add_argument("--template", type=Path, default=Path("data/sample_submission.csv"))
    parser.add_argument("--output", type=Path, help="Каталог нового прогона")
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--replay", action="store_true", help="Загрузить принятую модель из конфигурации")
    parser.add_argument("--pack", action="store_true", help="Запустить штатный упаковщик TXT")
    args = parser.parse_args()
    if args.pilot and (args.replay or args.pack):
        parser.error("--pilot нельзя сочетать с --replay или --pack")
    experiment = json.loads(args.config.read_bytes())["experiment_id"]
    saved_fit = None
    if args.replay:
        accepted = ACCEPTED_RUNS.get(experiment)
        if accepted is None:
            parser.error(f"Для {experiment} не указан каталог принятой модели")
        saved_fit = SUBMISSIONS / accepted / "fit"
        if not (saved_fit / "model.cbm").is_file():
            parser.error(f"Нужна сохранённая модель в {saved_fit / 'model.cbm'}")
    run_name = f"{experiment}-replay" if args.replay else f"{experiment}-repro"
    output = args.output or SUBMISSIONS / run_name
    packed = output / "submission-top10.txt"
    if args.pack and packed.exists():
        parser.error(f"Файл уже существует: {packed}. Укажите новый --output.")
    build_submission(args.config, args.template, output, args.pilot, saved_fit=saved_fit)
    if args.pack:
        packer = Path(__file__).resolve().parents[1] / "pack_submission.py"
        subprocess.run(
            [sys.executable, str(packer), str(output / "submission.csv"),
             "--candidates", "data/test.csv", "--output", str(packed)],
            check=True,
        )


if __name__ == "__main__":
    main()
