"""Символьный TF-IDF для встретившихся пар запроса и заголовка."""

import hashlib
import json
from collections.abc import Iterable
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer

from src.features import KEY_COLUMNS
from src.text_features import TEXT_COLUMNS, normalize_text


TFIDF_FEATURE = "char_tfidf_cosine"


def fit_tfidf_vocabulary(
    title_batches: Iterable[pd.Series],
    vectorizer_params: dict,
    max_fit_titles: int | None = None,
    random_seed: int = 42,
) -> tuple[TfidfVectorizer, dict]:
    """Обучить словарь на уникальных заголовках из обучающих порций."""
    titles: set[str] = set()
    for batch in title_batches:
        titles.update(normalize_text(text)[0] for text in batch.dropna().unique())
    titles.discard("")
    available = len(titles)
    fit_titles = sorted(titles)
    del titles
    if max_fit_titles is not None and available > max_fit_titles:
        rng = np.random.default_rng(random_seed)
        chosen = np.sort(rng.choice(available, max_fit_titles, replace=False))
        fit_titles = [fit_titles[i] for i in chosen]
    options = dict(vectorizer_params)
    options["ngram_range"] = tuple(options["ngram_range"])
    vectorizer = TfidfVectorizer(dtype=np.float32, **options)
    vectorizer.fit(fit_titles)
    return vectorizer, {
        "fit_titles": len(fit_titles), "available_train_titles": available,
        "vocabulary_size": len(vectorizer.vocabulary_),
    }


def score_tfidf(
    rows: pd.DataFrame, vectorizer: TfidfVectorizer, batch_size: int,
) -> tuple[np.ndarray, dict]:
    """Применить обученный словарь к парам запроса и заголовка."""
    raw = pd.concat([rows[name] for name in TEXT_COLUMNS], ignore_index=True)
    raw_ids, raw_texts = pd.factorize(raw.fillna(""))
    normalized = [normalize_text(text)[0] for text in raw_texts]
    text_ids, unique_texts = pd.factorize(pd.Index(normalized))
    texts = unique_texts.tolist()
    query_ids, title_ids = np.split(text_ids[raw_ids], 2)
    nonempty = np.array([bool(text) for text in texts])
    queries = np.unique(query_ids)
    query_vectors = vectorizer.transform([texts[i] for i in queries])
    query_rows = np.empty(len(texts), dtype=np.intp)
    query_rows[queries] = np.arange(len(queries))
    # Соседние пары с одним заголовком переиспользуют вектор внутри пакета.
    pairs, inverse = np.unique(
        np.column_stack((title_ids, query_ids)), axis=0, return_inverse=True
    )
    similarity = np.empty(len(pairs), dtype=np.float32)
    for start in range(0, len(pairs), batch_size):
        stop = start + batch_size
        title, query = pairs[start:stop].T
        titles, positions = np.unique(title, return_inverse=True)
        title_vectors = vectorizer.transform([texts[i] for i in titles])
        # Норма L2 превращает скалярное произведение в косинус.
        dots = query_vectors[query_rows[query]].multiply(
            title_vectors[positions]
        ).sum(axis=1)
        values = np.asarray(dots).ravel().clip(0, 1)
        values[~(nonempty[query] & nonempty[title])] = np.nan
        similarity[start:stop] = values
    return similarity[inverse], {
        "unique_texts": len(texts), "unique_pairs": len(pairs),
    }


def fit_and_score_tfidf(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    vectorizer_params: dict,
    batch_size: int,
    max_fit_titles: int | None = None,
    random_seed: int = 42,
) -> tuple[TfidfVectorizer, np.ndarray, dict]:
    """Обучить на заголовках train и оценить пары train и validation."""
    vectorizer, fit_info = fit_tfidf_vocabulary(
        [train["title"]], vectorizer_params, max_fit_titles, random_seed,
    )
    rows = pd.concat([train[list(TEXT_COLUMNS)], validation[list(TEXT_COLUMNS)]])
    scores, score_info = score_tfidf(rows, vectorizer, batch_size)
    return vectorizer, scores, fit_info | score_info


def load_or_build_tfidf(
    train: pd.DataFrame, validation: pd.DataFrame, settings: dict
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Сохранить словарь, IDF и скоры с привязкой к входному разбиению."""
    digest = hashlib.sha256(json.dumps(settings, sort_keys=True).encode())
    digest.update(sklearn.__version__.encode())
    for source in (Path(__file__), Path(__file__).with_name("text_features.py")):
        digest.update(source.read_bytes())
    columns = [*KEY_COLUMNS, *TEXT_COLUMNS]
    for rows in (train, validation):
        row_hashes = pd.util.hash_pandas_object(rows[columns], index=False)
        digest.update(len(rows).to_bytes(8, "little"))
        digest.update(row_hashes.to_numpy(dtype="<u8").tobytes())
    cache = Path(settings["cache_root"]) / digest.hexdigest()
    if not cache.exists():
        started = perf_counter()
        vectorizer, scores, info = fit_and_score_tfidf(
            train, validation, settings["vectorizer"], settings["batch_size"],
            settings.get("max_fit_titles"), settings["random_seed"],
        )
        info["feature_seconds"] = perf_counter() - started
        cache.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=cache.parent) as temp:
            staging = Path(temp) / "result"
            staging.mkdir()
            np.save(staging / "scores.npy", scores, allow_pickle=False)
            joblib.dump(vectorizer, staging / "vectorizer.joblib", compress=1)
            (staging / "info.json").write_text(json.dumps(info), encoding="utf-8")
            try:
                staging.rename(cache)
            except OSError:
                if not cache.is_dir():
                    raise
    scores = np.load(cache / "scores.npy", allow_pickle=False)
    info = json.loads((cache / "info.json").read_text(encoding="utf-8"))
    if scores.shape != (len(train) + len(validation),) or np.isinf(scores).any():
        raise ValueError("Некорректный кэш символьного TF-IDF")
    info["cache"] = cache.as_posix()
    return (
        train.assign(**{TFIDF_FEATURE: scores[:len(train)]}),
        validation.assign(**{TFIDF_FEATURE: scores[len(train):]}),
        info,
    )
