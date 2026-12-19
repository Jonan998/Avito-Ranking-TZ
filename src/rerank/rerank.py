"""Поправка к рейтингу по данным текущей выдачи."""

import numpy as np
import polars as pl

# Параметры выбраны на валидации и одинаковы для всех идентификаторов.
WEIGHTS = dict(
    near_cost_cos=0.45,
    near_bm_delta=0.012,
    price_pct=-0.1,
    int_joint_dist=-0.04,
    int_nmatch_delta=0.02,
    int_lead_rank=0.05,
    near_pmean=1.0,
    age_relative=-0.015,
    near_mean_delta=0.3,
    int_first=0.05,
)


def correction(part):
    paths = {
        "positive" if part == "train" else "test_x": ["age_relative"],
        f"{part}_ctx": ["price_pct"],
        f"{part}_near": [k for k in WEIGHTS if k.startswith("near_")],
        f"{part}_intent": [k for k in WEIGHTS if k.startswith("int_")],
    }
    frames = [
        pl.read_parquet(name + ".parquet", columns=cols) for name, cols in paths.items()
    ]
    if len(set(map(len, frames))) != 1:
        raise ValueError("Inconsistent row counts in correction features")
    cols = pl.concat(frames, how="horizontal").select(list(WEIGHTS))
    x = cols.to_numpy().astype(np.float64)
    if np.isinf(x).any():
        raise ValueError("Infinite correction feature")
    return np.nan_to_num(x) @ np.asarray(list(WEIGHTS.values()))
