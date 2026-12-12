import hashlib
from pathlib import Path

import pandas as pd
import pytest

from src.prepare import check_train_source, prepare_days


def test_prepare_groups_chunks_and_preserves_input(tmp_path: Path) -> None:
    source = tmp_path / "train.csv"
    source.write_text(
        "search_id,item_id,day,pctr,price,query,user_item_views_7d,target\n"
        '001,010,2,0.12345678901234567,3000000000,"NA",,3\n'
        '002,2,3,0.2,0,"",1,0\n'
        '001,2,2,0.1,100,"запрос",0,1\n',
        encoding="utf-8",
    )
    output = tmp_path / "prepared"

    prepare_days(source, output, chunk_size=1)
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    assert (output / "source.sha256").read_text("ascii") == digest
    check_train_source({"prepared_train": output, "train_csv_sha256": digest})
    with pytest.raises(ValueError, match="SHA-256"):
        check_train_source({"prepared_train": output, "train_csv_sha256": "wrong"})

    day_2 = pd.read_parquet(output / "day-2.parquet")
    day_3 = pd.read_parquet(output / "day-3.parquet")
    assert day_2["search_id"].tolist() == ["001", "001"]
    assert day_2["item_id"].tolist() == ["010", "2"]
    assert day_2["query"].tolist() == ["NA", "запрос"]
    assert day_2["price"].tolist() == [3_000_000_000, 100]
    assert day_2["pctr"].iloc[0] == float("0.12345678901234567")
    assert day_2["user_item_views_7d"].isna().tolist() == [True, False]
    assert day_2["user_item_views_7d"].iloc[1] == 0
    assert day_3["query"].isna().tolist() == [True]
