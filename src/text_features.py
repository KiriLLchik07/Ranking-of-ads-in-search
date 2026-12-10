"""Лексические признаки соответствия запроса заголовку объявления."""

import re
import unicodedata

import numpy as np
import pandas as pd


TEXT_COLUMNS = ("query", "title")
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


def build_text_features(candidates: pd.DataFrame) -> pd.DataFrame:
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
    for row, (query, title) in enumerate(pairs):
        _, query_words, query_numbers, query_models = text_data[query]
        _, title_words, title_numbers, title_models = text_data[title]
        if query_words and title_words:
            coverage = len(query_words & title_words) / len(query_words)
            phrase = f" {texts[query]} " in f" {texts[title]} "
            matches[row] = (
                coverage, phrase,
                len(query_numbers & title_numbers),
                len(query_models & title_models),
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
    return features
