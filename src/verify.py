"""Распаковка ответа и сверка всех позиций первой десятки с сортировкой NumPy."""

import base64
import hashlib
import sys
import zlib
from pathlib import Path
import numpy as np
import polars as pl


def verify(root):
    head, ident, data = Path("submission-top10.txt").read_text().splitlines()
    if head != "BOOTCAMP-TOP10-1":
        raise ValueError("Unknown packed format")
    sample = root / "packed_sample_submission.csv"
    if sample.exists() and sample.read_text().splitlines()[:2] != [head, ident]:
        raise ValueError("Packed sample and predictions refer to different tests")
    keys = ["search_id", "item_id"]
    d = pl.read_csv(
        "submission.csv", schema_overrides={k: pl.String for k in keys}
    ).sort(keys)
    digest = hashlib.sha256()
    for s, i in d.select(keys).iter_rows():
        digest.update(f"{len(s)}:{s}{len(i)}:{i}".encode())
    if digest.hexdigest() != ident:
        raise ValueError("Invalid candidate fingerprint")
    sizes = d["search_id"].rle().struct.field("len").to_numpy().astype(int)
    dtype = "u1" if max(sizes) <= 256 else "<u2" if max(sizes) <= 65536 else "<u4"
    actual = np.frombuffer(
        zlib.decompress(base64.b64decode(data, validate=True)), dtype=dtype
    )
    positions = np.arange(len(d)) - np.repeat(sizes.cumsum() - sizes, sizes)
    order = np.lexsort(
        (-d["score"].to_numpy(), np.repeat(np.arange(len(sizes)), sizes))
    )
    np.testing.assert_array_equal(actual, positions[order][positions < 10])
    print(
        "Verified",
        len(d),
        "pairs,",
        len(sizes),
        "searches,",
        len(actual),
        "top-10 positions",
    )


if __name__ == "__main__":
    verify(Path(sys.argv[1]))
