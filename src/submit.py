"""Формирование прогнозов и упаковка исходным скриптом организаторов."""

import subprocess
import sys
from pathlib import Path
import numpy as np
import polars as pl
from src.ensemble import predict


def submit(root, scores):
    keys = ["search_id", "item_id"]
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite ensemble prediction")
    test = pl.read_parquet("test.parquet", columns=keys + ["day"]).sort(
        "day", maintain_order=True
    )
    pred = test.select(keys).with_columns(pl.Series("score", scores))
    sample = pl.read_csv(
        root / "sample_submission.csv", schema_overrides={k: pl.String for k in keys}
    ).select(keys)
    submission = sample.join(
        pred, on=keys, how="left", validate="1:1", maintain_order="left"
    )
    if len(submission) != len(pred) or submission["score"].null_count():
        raise ValueError("Pair mismatch")
    submission.write_csv("submission.csv")
    subprocess.run(
        [
            sys.executable,
            str(root / "pack_submission.py"),
            "submission.csv",
            "--candidates",
            str(root / "test.csv.gz"),
            "--output",
            "submission-top10.txt",
        ],
        check=True,
    )


if __name__ == "__main__":
    submit(Path(sys.argv[1]), predict("full")["v16"])
