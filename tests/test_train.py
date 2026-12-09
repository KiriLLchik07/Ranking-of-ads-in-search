import pandas as pd

from src.train import make_rank_pool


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
