from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.evaluation import baseline_by_search, paired_intervals


def test_baseline_matches_keys_and_checks_stored_metric(tmp_path: Path) -> None:
    config = {"baseline_id": "E001", "baseline_artifacts": tmp_path}
    rows = pd.DataFrame({
        "search_id": ["01", "01", "02"], "item_id": ["2", "10", "1"],
        "pctr": [0.9, 0.1, 0.2], "target": [3, 0, 1],
    }, index=[3, 2, 1])
    folder = tmp_path / "day-3"
    folder.mkdir()
    saved = rows.drop(columns="target").rename(columns={"pctr": "score"})
    saved.iloc[::-1].to_parquet(folder / "predictions.parquet", index=False)
    metrics = folder / "metrics.json"
    metrics.write_text('{"ndcg_at_10": 1.0}', encoding="utf-8")
    assert baseline_by_search(config, rows, 3, False).to_dict() == {"01": 1, "02": 1}
    metrics.write_text('{"ndcg_at_10": 0.5}', encoding="utf-8")
    with pytest.raises(ValueError, match="метрика"):
        baseline_by_search(config, rows, 3, False)
    assert baseline_by_search(config, rows.iloc[:2], 3, True).to_dict() == {"01": 1}


def test_paired_bootstrap_uses_configured_seed_and_sample_count() -> None:
    rows = pd.DataFrame({"first": [0.0, 0.6, 1.0], "second": [0.3, 0.4, 0.2]})
    result = paired_intervals(
        rows, [("first", "second")], seed=7, bootstrap_samples=11,
    ).iloc[0]
    samples = np.random.default_rng(7).choice([-0.3, 0.2, 0.8], (11, 3))
    expected = np.quantile(samples.mean(axis=1), [0.025, 0.975])
    assert result.delta == pytest.approx(0.7 / 3)
    assert [result.lower_95, result.upper_95] == pytest.approx(expected)
