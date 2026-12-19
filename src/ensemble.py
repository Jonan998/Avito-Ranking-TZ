"""Перед объединением прогнозов стандартизируем их внутри каждой выдачи."""

from pathlib import Path
import numpy as np
import polars as pl
from src.models import matrix, split
from src.ranking import score
from src.rerank.attributes import adjustments
from src.rerank.history import search_prior
from src.rerank.peers import peer_adjustment, revisit_adjustment

REPEAT_WEIGHT = 0.30
KEEP = 125
CAT_WEIGHT = 0.25


def zscore(sizes, x):
    sizes = np.asarray(sizes, dtype=int)
    x = np.asarray(x, dtype=np.float64)
    if x.shape != (sizes.sum(),) or np.any(sizes <= 0) or not np.isfinite(x).all():
        raise ValueError("Invalid group sizes or scores")
    starts = sizes.cumsum() - sizes

    def mean(a):
        return np.repeat(np.add.reduceat(a, starts) / sizes, sizes)

    centered = x - mean(x)
    return centered / np.maximum(np.sqrt(mean(centered**2)), 1.0e-8)


def blend(sizes, first, second):
    return (1 - CAT_WEIGHT) * zscore(sizes, first) + CAT_WEIGHT * zscore(sizes, second)


def price_change(history, rows, end_day):
    """Учитываем прошлые цены, включая показы без кликов. Для нового объявления поправка равна нулю."""
    past = (
        history.filter(pl.col("day") <= end_day)
        .group_by("item_id")
        .agg(pl.col("price").mean().alias("past_price"))
    )
    joined = rows.select("item_id", "price").join(
        past, on="item_id", how="left", validate="m:1", maintain_order="left"
    )
    change = ((pl.col("price") + 1) / (pl.col("past_price") + 1)).log().clip(-1, 1)
    return -0.65 * joined.select(change.fill_null(0)).to_series().to_numpy()


def select_indices(gain):
    """При равном приросте выбираем более ранний столбец. Сохраняем исходный порядок признаков."""
    return np.sort(np.argsort(-np.asarray(gain), kind="stable")[:KEEP])


def inputs(name):
    tr, va, tg, vg, y, ideal, days = split(name)
    data = matrix("train", "focus")
    gain = np.load(f"{name}_focus_gain.npy")
    if len(gain) != data.width:
        raise ValueError("Gain and feature counts differ")
    cols = [data.columns[i] for i in select_indices(gain)]
    Path(f"{name}_features.txt").write_text("\n".join(cols) + "\n", encoding="utf-8")
    data = data.select(cols)
    if name == "full":
        x = data.to_numpy(order="fortran")
        del data
        v = matrix("test", "focus").select(cols).to_numpy(order="fortran")
        vg = (
            pl.read_parquet("test_rows.parquet", columns=["search_id"])["search_id"]
            .rle()
            .struct.field("len")
            .to_numpy()
            .astype(int)
        )
    else:
        x = data.filter(tr).to_numpy(order="fortran")
        v = data.filter(va).to_numpy(order="fortran")
    if x.shape != (tg.sum(), len(cols)) or v.shape != (vg.sum(), len(cols)):
        raise ValueError("Incomplete train or prediction groups")
    return x, v, y[tr], tg, ideal[tr], vg, int(days[tr].max())


def train_cat(name, x, v, y, g, idcg):
    from catboost import CatBoostRanker, Pool

    threads = 5 if name == "full" else 2
    model = CatBoostRanker(
        loss_function="QuerySoftMax",
        depth=6,
        iterations=190,
        learning_rate=0.09,
        l2_leaf_reg=4,
        random_seed=703,
        bootstrap_type="Bernoulli",
        subsample=0.85,
        rsm=0.8,
        allow_writing_files=False,
        border_count=64,
        thread_count=threads,
        verbose=False,
    )
    pool = Pool(
        x,
        label=(y / idcg).astype("float32"),
        group_id=np.repeat(np.arange(len(g)), g),
        thread_count=threads,
    )
    model.fit(pool)
    if name == "full":
        model.save_model("selected_cat.cbm")
    return model.predict(v, thread_count=threads)


def combine(sizes, v6, cat, correction, controls=None):
    estimates = {
        "v6": v6,
        "cat_mix": blend(sizes, v6, cat),
        "v7": blend(sizes, v6 + correction, cat),
    }
    if controls:
        for tag, values in controls.items():
            estimates[tag] = blend(sizes, v6, values)
    return estimates


def predict(name, ablation=False):
    v6 = score(name)[1]
    x, v, y, tg, idcg, sizes, end = inputs(name)
    print(
        f"Fitting {name} CatBoost on {len(x)} rows, {x.shape[1]} features", flush=True
    )
    ct = train_cat(name, x, v, y, tg, idcg)
    controls = {}
    if ablation:
        from experiments.ablation import alternatives

        controls = alternatives(x, v, y, tg, idcg, sizes)
    del x, v
    rows = pl.read_parquet(
        "test_rows.parquet" if name == "full" else "train_rows.parquet",
        columns=["search_id", "item_id", "price", "query", "title", "pctr"],
    )
    context = pl.read_parquet(
        "test_x.parquet" if name == "full" else "positive.parquet",
        columns=[
            "category",
            "pctr",
            "user_item_views_7d",
            "user_item_hours_since_view",
        ],
    )
    if name != "full":
        mask = split(name)[1]
        rows = rows.filter(mask)
        context = context.filter(mask)
    history = pl.read_parquet("history.parquet")
    correction = price_change(history.select("day", "item_id", "price"), rows, end)
    estimates = combine(sizes, v6, ct, correction, controls)
    estimates["v8"] = estimates["v7"] + adjustments(rows, context["category"])
    estimates["peers"] = estimates["v8"] + peer_adjustment(rows, context["pctr"])
    estimates["v9"] = estimates["peers"] + revisit_adjustment(
        context["user_item_views_7d"], context["user_item_hours_since_view"]
    )
    estimates["v10"] = estimates["v9"] + REPEAT_WEIGHT * search_prior(
        history, rows, end
    )
    del history
    from src.rerank.coverage_prior import adjust, competition, coverage

    text = coverage(pl.read_parquet("rawtexts.parquet"), rows, end)
    rivals = competition(rows)
    estimates["text"] = estimates["v10"] + 0.25 * (text / 3.0)
    estimates["v11"] = adjust(estimates["v10"], text, rivals)
    from src.rerank.exposure import apply_exposure
    from src.rerank.title_context import correction as title_context
    estimates = apply_exposure(estimates, sizes, name)
    estimates["v14"] = estimates["v13"] + title_context(rows["title"])
    from src.rerank.information import correction as detail_score
    estimates["v15"] = estimates["v14"] + detail_score(rows)
    from src.rerank.bands import penalty as band_penalty
    estimates["v16"] = estimates["v15"] - band_penalty(
        sizes, rows["pctr"], context["category"]
    )
    return estimates
