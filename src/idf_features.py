"""Покрытие запроса с весами слов из обучающих заголовков."""

import hashlib
import json
from collections import Counter
from math import fsum, log
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd

from src.features import KEY_COLUMNS
from src.text_features import TEXT_COLUMNS, normalize_text


IDF_COVERAGE = "query_idf_coverage"


def fit_idf(titles: pd.Series) -> tuple[dict[str, float], float, int]:
    """Посчитать частоты по уникальным непустым нормализованным заголовкам."""
    documents = {normalize_text(title)[0] for title in titles.dropna().unique()}
    documents.discard("")
    document_count = len(documents)
    frequency: Counter[str] = Counter()
    for title in documents:
        frequency.update(set(title.split()))
    unknown = log(document_count + 1) + 1
    weights = {
        word: log((document_count + 1) / (count + 1)) + 1
        for word, count in frequency.items()
    }
    return weights, unknown, document_count


def idf_coverage(
    rows: pd.DataFrame, weights: dict[str, float], unknown: float
) -> np.ndarray:
    """Посчитать взвешенную долю совпадений, сохраняя исходный порядок строк."""
    raw_ids, raw_texts = pd.factorize(
        pd.concat([rows[name] for name in TEXT_COLUMNS], ignore_index=True).fillna("")
    )
    text_ids, texts = pd.factorize(
        pd.Index([normalize_text(text)[0] for text in raw_texts])
    )
    queries, titles = np.split(text_ids[raw_ids], 2)
    words = [set(text.split()) for text in texts]
    totals = {
        query: fsum(weights.get(word, unknown) for word in words[query])
        for query in np.unique(queries)
    }
    pairs, inverse = np.unique(
        np.column_stack((queries, titles)), axis=0, return_inverse=True
    )
    values = np.full(len(pairs), np.nan, dtype=np.float32)
    for index, (query, title) in enumerate(pairs):
        if totals[query] and words[title]:
            matched = words[query] & words[title]
            values[index] = fsum(weights.get(word, unknown) for word in matched) / totals[query]
    return values[inverse]


def load_or_build_idf_coverage(
    fit_titles: pd.Series,
    train: pd.DataFrame,
    validation: pd.DataFrame,
    cache_root: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Сохранить словарь и признак с привязкой к входным строкам и коду."""
    digest = hashlib.sha256()
    for source in (Path(__file__), Path(__file__).with_name("text_features.py")):
        digest.update(source.read_bytes())
    columns = [*KEY_COLUMNS, *TEXT_COLUMNS]
    for source_rows in (fit_titles, train[columns], validation[columns]):
        hashes = pd.util.hash_pandas_object(source_rows, index=False)
        digest.update(len(hashes).to_bytes(8, "little"))
        digest.update(hashes.to_numpy(dtype="<u8").tobytes())
    cache = cache_root / digest.hexdigest()
    if not cache.exists():
        started = perf_counter()
        weights, unknown, document_count = fit_idf(fit_titles)
        scores = np.concatenate([
            idf_coverage(train, weights, unknown),
            idf_coverage(validation, weights, unknown),
        ])
        info = {
            "fit_titles": document_count,
            "vocabulary_size": len(weights),
            "unknown_weight": unknown,
            "feature_seconds": perf_counter() - started,
        }
        cache_root.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=cache_root) as temp:
            staging = Path(temp) / "result"
            staging.mkdir()
            np.save(staging / "scores.npy", scores, allow_pickle=False)
            (staging / "weights.json").write_text(
                json.dumps({"weights": weights, "unknown_weight": unknown}, ensure_ascii=False),
                encoding="utf-8",
            )
            (staging / "info.json").write_text(json.dumps(info), encoding="utf-8")
            try:
                staging.rename(cache)
            except OSError:
                if not cache.is_dir():
                    raise
    scores = np.load(cache / "scores.npy", allow_pickle=False)
    info = json.loads((cache / "info.json").read_text(encoding="utf-8"))
    if scores.shape != (len(train) + len(validation),) or (
        (scores < 0) | (scores > 1)
    ).any():
        raise ValueError("Некорректный кэш покрытия запроса с весами IDF")
    info["cache"] = cache.as_posix()
    return (
        train.assign(**{IDF_COVERAGE: scores[:len(train)]}),
        validation.assign(**{IDF_COVERAGE: scores[len(train):]}),
        info,
    )
