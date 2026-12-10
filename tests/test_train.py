import pandas as pd

from src.train import make_lambdarank_data, make_rank_pool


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
