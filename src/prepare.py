"""Разложить исходный CSV по дням в формате Parquet."""

import argparse
import hashlib
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


CSV_DTYPES = {
    "search_id": "string[pyarrow]",
    "item_id": "string[pyarrow]",
    "day": "UInt8",
    "pctr": "float64",
    "price": "UInt32",
    "item_age_days": "float64",
    "category": "UInt8",
    "location_id": "UInt32",
    "query": "string[pyarrow]",
    "title": "string[pyarrow]",
    "user_known": "UInt8",
    "user_history_present": "UInt8",
    "user_views_7d": "UInt16",
    "user_item_views_7d": "UInt16",
    "user_logcat_views_7d": "UInt16",
    "user_item_hours_since_view": "float64",
    "user_logcat_view_share_7d": "float64",
    "user_logcat_hours_since_view": "float64",
    "user_logcat_median_view_price_7d": "float64",
    "price_vs_user_logcat_median_7d": "float64",
    "target": "UInt8",
}


def file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_train_source(config: dict) -> None:
    """Сверить источник новых Parquet. В исходном кэше E007 хеш не записан."""
    expected = config.get("train_csv_sha256")
    checksum = Path(config["prepared_train"]) / "source.sha256"
    if expected and checksum.exists() and checksum.read_text("ascii").strip() != expected:
        raise ValueError("SHA-256 источника train не совпадает с конфигурацией")


def prepare_days(
    source: Path, output_dir: Path, chunk_size: int = 100_000
) -> None:
    """Сохранить один файл на день в новом каталоге."""
    if output_dir.exists():
        raise FileExistsError(output_dir)
    output_dir.parent.mkdir(parents=True, exist_ok=True)

    # Публикуем каталог после закрытия всех файлов. Ошибка чтения не оставит
    # частичный набор данных под именем готового кэша.
    with TemporaryDirectory(dir=output_dir.parent) as temp:
        staging = Path(temp) / "prepared"
        staging.mkdir()
        (staging / "source.sha256").write_text(file_sha256(source), encoding="ascii")
        with ExitStack() as stack:
            chunks = stack.enter_context(pd.read_csv(
                source,
                chunksize=chunk_size,
                dtype=CSV_DTYPES,
                keep_default_na=False,
                na_values=[""],
            ))
            writers: dict[int, pq.ParquetWriter] = {}
            for chunk in chunks:
                if chunk["day"].isna().any():
                    raise ValueError("У каждого показа должен быть день")
                for day, rows in chunk.groupby("day", sort=False):
                    table = pa.Table.from_pandas(rows, preserve_index=False)
                    if day not in writers:
                        writer = pq.ParquetWriter(
                            staging / f"day-{day}.parquet", table.schema
                        )
                        writers[day] = stack.enter_context(writer)
                    writers[day].write_table(table)
            if not writers:
                raise ValueError("Исходный CSV не содержит показов")
        staging.rename(output_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    prepare_days(args.source, args.output_dir)


if __name__ == "__main__":
    main()
