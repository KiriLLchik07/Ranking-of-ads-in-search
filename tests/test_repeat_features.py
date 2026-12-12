import pandas as pd
import pytest

from src.repeat_features import (
    PAST_IMPRESSIONS, PAST_PCTR_DELTA, past_pctr_context, repeat_signal,
)


def test_past_context_uses_only_previous_days_and_preserves_missing_scores() -> None:
    source = pd.DataFrame({
        "day": [0, 0, 1, 1], "search_id": ["a", "b", "c", "d"],
        "item_id": ["i", "i", "i", "j"], "pctr": [0.2, 0.6, None, None],
    })
    rows = pd.DataFrame({
        "day": [2, 2, 2, 2], "search_id": ["e"] * 4,
        "item_id": ["i", "j", "k", "i"], "pctr": [0.5, 0.9, 0.8, None],
    }, index=[4, 6, 8, 9])
    stats = past_pctr_context(rows, source, 2)
    assert stats.index.equals(rows.index)
    assert stats[PAST_IMPRESSIONS].tolist() == [3, 1, 0, 3]
    assert stats["past_pctr_count"].tolist() == [2, 0, 0, 2]
    assert stats[PAST_PCTR_DELTA].iloc[0] == pytest.approx(0.1)
    assert stats[PAST_PCTR_DELTA].iloc[1:].isna().all()
    assert repeat_signal(stats, shrinkage=3).tolist() == pytest.approx([0.04, 0, 0, 0])
    with pytest.raises(ValueError, match="прошлых дней"):
        past_pctr_context(rows, source.assign(day=2), 2)
