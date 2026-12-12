from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
from catboost import CatBoostRanker

from src.train import (
    informative_searches, load_split, make_lambdarank_data, make_rank_pool, select_trees,
)


def test_explicit_prefixes_keep_baseline_and_choose_shortest_tie() -> None:
    rows = pd.DataFrame({
        "search_id": ["a", "a"], "item_id": ["1", "2"], "target": [0, 3],
    })
    model = Mock(spec=CatBoostRanker)
    model.predict.side_effect = [
        np.array([2.0, 1.0]), np.array([1.0, 2.0]), np.array([0.0, 1.0]),
    ]
    baseline = pd.Series({"a": 0.8})
    trees, curve, by_search = select_trees(
        model, rows, rows, baseline, {"thread_count": 1},
        {"evaluation_trees": [10, 20, 30]}, 30,
    )
    assert trees == 20
    assert [point["trees"] for point in curve] == [10, 20, 30]
    assert by_search[0].equals(baseline)
    assert by_search[20].loc["a"] == 1


def test_split_rejects_unclosed_labels(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="хотя бы один день"):
        load_split(tmp_path, [0, 2], 3)


def test_split_preserves_validation_and_rejects_shared_ids(tmp_path: Path) -> None:
    rows = pd.DataFrame({
        "search_id": ["a", "b", "a", "b"], "item_id": ["1", "1", "2", "2"],
        "pctr": 0.5, "price": 0, "item_age_days": 1, "category": 1,
        "location_id": 1, "target": [0, 0, 1, 0],
    })
    rows.assign(day=0).to_parquet(tmp_path / "day-0.parquet")
    rows.assign(day=2, search_id="c" + rows.search_id).to_parquet(
        tmp_path / "day-2.parquet"
    )
    train, validation = load_split(tmp_path, [0], 2)
    assert informative_searches(train).item_id.tolist() == ["1", "2"]
    assert validation.search_id.tolist() == ["ca", "cb", "ca", "cb"]

    rows.assign(day=3).to_parquet(tmp_path / "day-3.parquet")
    with pytest.raises(ValueError, match="нескольких днях"):
        load_split(tmp_path, [0], 3)


def test_rank_pool_keeps_groups_and_original_labels_aligned() -> None:
    rows = pd.DataFrame({
        "search_id": ["b", "a", "b", "a"],
        "item_id": ["02", "1", "2", "2"],
        "pctr": [0.8, 0.1, 0.2, 0.4],
        "price": [0, None, 100, 30],
        "item_age_days": [1, 2, 3, 4],
        "category": [3, 4, 3, 4],
        "location_id": [2, None, 3, 3],
        "target": [3, 0, 0, 1],
    })

    ordered, pool = make_rank_pool(rows)

    assert ordered["search_id"].tolist() == ["a", "a", "b", "b"]
    assert ordered["item_id"].tolist() == ["1", "2", "02", "2"]
    assert pool.get_label().tolist() == [0, 1, 3, 0]
    groups = pool.get_group_id_hash()
    assert groups[0] == groups[1] and groups[2] == groups[3]
    assert groups[0] != groups[2]
    names = pool.get_feature_names()
    assert len(names) == 17
    assert {"search_id", "item_id", "target"}.isdisjoint(names)
    assert [names[index] for index in pool.get_cat_feature_indices()] == [
        "category", "location_id"
    ]
    _, control = make_rank_pool(rows, ["pctr"])
    assert control.get_feature_names() == ["pctr"]
    assert control.get_cat_feature_indices() == []
    assert control.get_label().tolist() == pool.get_label().tolist()


def test_lambdarank_uses_group_sizes_and_training_categories() -> None:
    train = pd.DataFrame({
        "search_id": ["b", "a", "b", "a", "b"],
        "item_id": ["02", "1", "2", "2", "3"],
        "pctr": [0.8, 0.1, 0.2, 0.4, 0.3],
        "price": [0, 40, 100, 30, 50],
        "item_age_days": [1, 2, 3, 4, 5],
        "category": [3, 4, 3, 4, 3],
        "location_id": [2, 2, 3, 3, 2],
        "target": [3, 0, 0, 1, 1],
    })
    validation = train.iloc[[1, 3]].assign(
        search_id="c", category=[4, 99], location_id=[77, 3]
    )

    dataset, ordered, features = make_lambdarank_data(train, validation)

    assert dataset.get_group().tolist() == [2, 3]
    assert dataset.get_label().tolist() == [0, 1, 3, 0, 1]
    assert dataset.data.shape == (5, 17)
    assert ordered["item_id"].tolist() == ["1", "2"]
    assert list(features["category"].cat.categories) == ["3", "4"]
    assert list(features["location_id"].cat.categories) == ["2", "3"]
    assert features["category"].isna().tolist() == [False, True]
    assert features["location_id"].isna().tolist() == [True, False]
