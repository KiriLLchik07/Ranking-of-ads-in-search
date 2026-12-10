import pandas as pd
import pytest

from src.text_features import build_text_features, normalize_text


def test_normalization_preserves_models_numbers_and_dimensions() -> None:
    normalized, hidden = normalize_text(
        " Ёлка, 10 × 20х30 см, SM‑G991B, 2,5 мм. [СКРЫТО] 10-20 "
    )

    assert normalized == "елка 10x20x30 см smg991b 2.5 мм 10 20"
    assert hidden
    assert normalize_text("стол-120-см PS-5") == ("стол 120 см ps5", False)
    assert normalize_text("32х22-15х10 15,5×20мм") == (
        "32x22 15x10 15.5x20 мм", False
    )
    assert normalize_text("Резьба M12x1,5") == ("резьба m12x1.5", False)


def test_text_features_match_whole_tokens_and_rank_inside_search() -> None:
    rows = pd.DataFrame({
        "search_id": ["001", "002", "001", "001", "001"],
        "query": ["Чехол SM‑G991B 10 × 20"] * 5,
        "title": [
            "чехольчик SM-G991B 10х20",
            "чехол",
            "новый чехол smg991b 10x20",
            "10 x 20 чехол SM-G991B",
            None,
        ],
    }, index=[4, 9, 4, 2, 1])

    features = build_text_features(rows)

    assert features.index.equals(rows.index)
    assert features.query_word_coverage.iloc[:4].tolist() == pytest.approx(
        [2 / 3, 1 / 3, 1, 1]
    )
    assert features.query_in_title.tolist() == [
        False, False, True, False, False
    ]
    assert features.query_number_matches.tolist() == [2, 0, 2, 2, 0]
    assert features.query_model_matches.tolist() == [1, 0, 1, 1, 0]
    assert features.text_match_rank.iloc[:4].tolist() == [2, 1, 1, 1]
    assert pd.isna(features.text_match_rank.iloc[-1])


def test_empty_text_and_hidden_marker_have_separate_flags() -> None:
    rows = pd.DataFrame({
        "search_id": ["001"] * 4,
        "query": [None, "[скрыто]", "стол стол", "стол"],
        "title": ["Стол", "Стол", "стол [скрыто]", "!!!"],
    })

    features = build_text_features(rows)

    assert features.query_is_empty.tolist() == [True, True, False, False]
    assert features.query_has_hidden.tolist() == [False, True, False, False]
    assert features.title_is_empty.tolist() == [False, False, False, True]
    assert features.title_has_hidden.tolist() == [False, False, True, False]
    assert features.query_token_count.tolist() == [0, 0, 2, 1]
    assert features.title_token_count.tolist() == [1, 1, 1, 0]
    assert features.query_word_coverage.isna().tolist() == [
        True, True, False, True
    ]
    assert features.query_word_coverage.iloc[2] == 1
    assert not features.query_in_title.any()
