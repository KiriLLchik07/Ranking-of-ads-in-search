"""Лексические признаки соответствия запроса заголовку объявления."""

import re
import unicodedata
from collections import Counter
from math import fsum, log

import numpy as np
import pandas as pd


TEXT_COLUMNS = ("query", "title")
LOCAL_IDF_COVERAGE = "query_local_idf_coverage"
TITLE_WORD_COVERAGE = "title_word_coverage"
QUERY_BIGRAM_COVERAGE = "query_bigram_coverage"
EXTRA_TEXT_FEATURES = (TITLE_WORD_COVERAGE, QUERY_BIGRAM_COVERAGE)
TEXT_FEATURES = (
    "query_is_empty",
    "title_is_empty",
    "query_has_hidden",
    "title_has_hidden",
    "query_token_count",
    "title_token_count",
    "query_word_coverage",
    "query_in_title",
    "query_number_matches",
    "query_model_matches",
    "text_match_rank",
)

_HIDDEN = re.compile(r"\[\s*скрыто\s*\]")
_DIMENSION_SEPARATOR = re.compile(r"(?<=\d)\s*[xх×]\s*(?=\d)")
_DECIMAL_COMMA = re.compile(r"(?<=\d),(?=\d)")
_HYPHEN = re.compile(r"[-‐‑–—]")
_HYPHENATED = re.compile(r"(?<![^\W_])[^\W_]+(?:[-‐‑–—][^\W_]+)+")
_SHORT_MODEL_PREFIX = re.compile(r"[a-z]{1,4}|[а-я]")
_NUMBER = r"\d+(?:\.\d+)?"
_DIMENSION = rf"{_NUMBER}(?:x{_NUMBER})+"
_NUMBER_TOKEN = re.compile(_NUMBER)
_DIMENSION_TOKEN = re.compile(_DIMENSION)
_TOKEN = re.compile(
    rf"(?<![^\W_])(?:{_DIMENSION}|\d+\.\d+)|(?:[^\W_]|(?<=\d)\.(?=\d))+"
)


def _is_model(token: str) -> bool:
    return (
        any(char.isalpha() for char in token)
        and any(char.isdecimal() for char in token)
        and _DIMENSION_TOKEN.fullmatch(token) is None
    )


def _normalize_hyphenated(match: re.Match[str]) -> str:
    parts = _HYPHEN.split(match[0])
    # Убираем дефис у кодов вроде SM-G991B и PS-5.
    has_model_part = any(_is_model(part) for part in parts)
    has_numeric_suffix = _SHORT_MODEL_PREFIX.fullmatch(parts[0]) and all(
        part.isdecimal() for part in parts[1:]
    )
    if not parts[0].isdecimal() and (has_model_part or has_numeric_suffix):
        return "".join(parts)
    return " ".join(parts)


def normalize_text(value: str) -> tuple[str, bool]:
    """Вернуть нормализованный текст и флаг маркера скрытых данных."""
    text = unicodedata.normalize("NFKC", value).casefold().replace("ё", "е")
    text, hidden = _HIDDEN.subn(" ", text)
    text = _DIMENSION_SEPARATOR.sub("x", text)
    text = _DECIMAL_COMMA.sub(".", text)
    text = _HYPHENATED.sub(_normalize_hyphenated, text)
    return " ".join(_TOKEN.findall(text)), bool(hidden)


def normalized_queries(queries: pd.Series) -> pd.Series:
    """Нормализовать каждую уникальную строку один раз, сохранив индекс."""
    raw = queries.fillna("")
    normalized = {value: normalize_text(value)[0] for value in raw.unique()}
    return raw.map(normalized)


def _describe_text(text: str) -> tuple[int, set[str], set[str], set[str]]:
    tokens = text.split()
    words = set(tokens)
    numbers = set()
    models = set()
    for token in words:
        if _NUMBER_TOKEN.fullmatch(token):
            numbers.add(token)
        elif _DIMENSION_TOKEN.fullmatch(token):
            numbers.update(token.split("x"))
        elif _is_model(token):
            models.add(token)
    return len(tokens), words, numbers, models


def _local_idf_coverage(
    candidates: pd.DataFrame,
    query_ids: np.ndarray,
    title_ids: np.ndarray,
    words: list[set[str]],
    coverage: np.ndarray,
) -> np.ndarray:
    """Взвесить покрытие по частотам слов среди заголовков одной выдачи."""
    result = coverage.copy()
    for positions in candidates.groupby("search_id", sort=False).indices.values():
        titles = [words[title_ids[position]] for position in positions]
        count = sum(bool(title) for title in titles)
        if count <= 1:
            continue
        frequencies: Counter[str] = Counter()
        for title in titles:
            frequencies.update(title)
        weights = {}
        for query in set(query_ids[positions]):
            weights[query] = {
                token: log((count + 1) / (frequencies[token] + 1)) + 1
                for token in words[query]
            }
        totals = {query: fsum(values.values()) for query, values in weights.items()}
        for position, title in zip(positions, titles, strict=True):
            query = query_ids[position]
            if totals[query] and title:
                matched = title & words[query]
                result[position] = fsum(weights[query][token] for token in matched) / totals[query]
    return result


def build_text_features(
    candidates: pd.DataFrame, *, include_local_idf: bool = False,
    extra_features: tuple[str, ...] = (),
) -> pd.DataFrame:
    """Вернуть признаки для целых выдач в исходном порядке строк."""
    raw = pd.concat(
        [candidates[name] for name in TEXT_COLUMNS], ignore_index=True
    )
    raw_ids, raw_texts = pd.factorize(raw.fillna(""))
    descriptions = [normalize_text(text) for text in raw_texts]
    normalized = pd.Index([text for text, _ in descriptions])
    text_ids, unique_texts = pd.factorize(normalized)
    texts = unique_texts.tolist()
    hidden = np.array([flag for _, flag in descriptions], dtype=bool)

    query_raw, title_raw = np.split(raw_ids, 2)
    query_ids, title_ids = text_ids[query_raw], text_ids[title_raw]
    text_data = [_describe_text(text) for text in texts]
    lengths = np.array([info[0] for info in text_data], dtype=np.int32)

    # Считаем совпадения один раз для каждой пары нормализованных текстов.
    pairs, inverse = np.unique(
        np.column_stack((query_ids, title_ids)), axis=0, return_inverse=True
    )
    matches = np.zeros((len(pairs), 4), dtype=np.float32)
    matches[:, 0] = np.nan
    extra = {name: np.full(len(pairs), np.nan, dtype=np.float32) for name in extra_features}
    bigrams = []
    if QUERY_BIGRAM_COVERAGE in extra:
        for text in texts:
            tokens = text.split()
            bigrams.append(set(zip(tokens, tokens[1:])))
    for row, (query, title) in enumerate(pairs):
        _, query_words, query_numbers, query_models = text_data[query]
        _, title_words, title_numbers, title_models = text_data[title]
        if query_words and title_words:
            common = len(query_words & title_words)
            coverage = common / len(query_words)
            phrase = f" {texts[query]} " in f" {texts[title]} "
            matches[row] = (
                coverage, phrase,
                len(query_numbers & title_numbers),
                len(query_models & title_models),
            )
            if TITLE_WORD_COVERAGE in extra:
                extra[TITLE_WORD_COVERAGE][row] = common / len(title_words)
            if bigrams and bigrams[query]:
                extra[QUERY_BIGRAM_COVERAGE][row] = (
                    len(bigrams[query] & bigrams[title]) / len(bigrams[query])
                )

    coverage, phrase, number_matches, model_matches = matches[inverse].T
    features = pd.DataFrame({
        "query_is_empty": lengths[query_ids] == 0,
        "title_is_empty": lengths[title_ids] == 0,
        "query_has_hidden": hidden[query_raw],
        "title_has_hidden": hidden[title_raw],
        "query_token_count": lengths[query_ids],
        "title_token_count": lengths[title_ids],
        "query_word_coverage": coverage,
        "query_in_title": phrase.astype(bool),
        "query_number_matches": number_matches.astype(np.int32),
        "query_model_matches": model_matches.astype(np.int32),
    }, index=candidates.index)
    by_search = features["query_word_coverage"].groupby(
        candidates["search_id"], sort=False
    )
    features["text_match_rank"] = by_search.rank(
        method="dense", ascending=False
    )
    if include_local_idf:
        features[LOCAL_IDF_COVERAGE] = _local_idf_coverage(
            candidates, query_ids, title_ids, [info[1] for info in text_data], coverage
        )
    for column, scores in extra.items():
        features[column] = scores[inverse]
    return features
