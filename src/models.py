"""Обучение и прогноз LightGBM на полных выдачах в порядке дней показа."""

import numpy as np
import polars as pl
from src.base import listwise

V4 = ("match_list", "focus_list")
V5 = V4 + ("ctx_list",)
BLOCKS = ("base", "extra", "text", "ctx", "match", "focus")


def matrix(part, mode):
    data = pl.read_parquet("positive.parquet" if part == "train" else "test_x.parquet")
    for channel in BLOCKS[1 : BLOCKS.index(mode) + 1]:
        data = data.hstack(pl.read_parquet(f"{part}_{channel}.parquet"))
    forbidden = {"day", "target", "item_id", "search_id", "index", "score"}
    if forbidden.intersection(data.columns):
        raise ValueError("Disallowed feature")
    return data


def split(name):
    with np.load("labels.npz") as z:
        days, y, g, ideal = [z[k] for k in ["days", "y", "g", "ideal"]]
    gd = days[g.cumsum() - g]
    np.testing.assert_array_equal(days, np.repeat(gd, g))
    train_end, valid_days = {
        "dev": (1, [3, 4]),
        "check": (0, [2]),
        "gap": (0, [4]),
        "later": (2, [4]),
        "full": (4, []),
    }[name]
    if valid_days and min(valid_days) - train_end < 2:
        raise ValueError("The outcome window reaches validation")
    train = days <= train_end
    valid = np.isin(days, valid_days)
    return train, valid, g[gd <= train_end], g[np.isin(gd, valid_days)], y, ideal, days


def combine_v4(p):
    return (p["match_list"] + p["focus_list"]) / 2


def predictions(name, recipes):
    return {recipe: np.load(f"{name}_{recipe}.npy") for recipe in recipes}


def run(name, recipes):
    tr, va, tg, _, y, ideal, _ = split(name)
    for recipe in recipes:
        mode, kind = recipe.split("_")
        data = matrix("train", mode)
        tx = data.filter(tr) if name != "full" else data
        vx = data.filter(va) if name != "full" else matrix("test", mode)
        del data
        if tx.schema != vx.schema:
            raise ValueError("Feature order or types differ")
        print(name, recipe, tx.shape, vx.shape, flush=True)
        args = tx, y[tr], tg, ideal[tr]
        if kind == "list":
            model = listwise(*args, 160)
        else:
            raise ValueError(kind)
        scores = model.predict(vx.to_numpy(), num_threads=1, raw_score=True)
        if scores.shape != (len(vx),) or not np.isfinite(scores).all():
            raise ValueError("Invalid prediction")
        np.save(f"{name}_{recipe}.npy", scores)
        if mode == "focus":
            np.save(
                f"{name}_focus_gain.npy",
                model.feature_importance(importance_type="gain"),
            )
        if name == "full":
            model.save_model(f"{recipe}.lgb")
        del tx, vx, args, model


def combine_v5(p):
    """Модель контекста сглаживает прогнозы двух моделей с дополнительными текстовыми признаками."""
    return 0.8 * combine_v4(p) + 0.2 * p["ctx_list"]
