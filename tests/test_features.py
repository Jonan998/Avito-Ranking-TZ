"""Проверка на локальном фрагменте исходного CSV. Данные читаются при запуске."""

from pathlib import Path
import sys
from polars.testing import assert_frame_equal
import polars as pl
from src.prepare import BLOCKS, build_block, KEYS


def check(data):
    raw = pl.read_csv(
        data / "train.csv.gz",
        n_rows=3000,
        infer_schema_length=3000,
        schema_overrides={k: pl.String for k in KEYS + ["query", "title"]},
    ).sort(KEYS)
    # Берём целые выдачи, меняем метки и добавляем независимую выдачу.
    keys = raw["search_id"].unique(maintain_order=True).head(5)
    left = raw.filter(pl.col("search_id").is_in(keys.implode()))
    right = raw.filter(pl.col("search_id") == raw["search_id"][-1])
    changed = left.with_columns(pl.lit(3).alias("target"), pl.lit(-10).alias("day"))
    for block, fn in BLOCKS.items():
        reference = build_block(left, fn)
        assert_frame_equal(reference, build_block(changed, fn), check_exact=True)
        combined = build_block(pl.concat([left, right]), fn).head(len(left))
        assert_frame_equal(reference, combined, abs_tol=1e-6, rel_tol=1e-6)
        assert_frame_equal(
            reference, build_block(left.drop("target", "day"), fn), check_exact=True
        )
        print("Independent of target, day and other searches:", block)


if __name__ == "__main__":
    check(Path(sys.argv[1]))
