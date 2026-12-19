"""Учёт редких слов запроса и цен конкурирующих предложений в одной выдаче."""

import numpy as np
import polars as pl
from rapidfuzz import process, fuzz
from src.features.vocab import tokens


def intent(q, titles):
    terms = tokens(q) or [""]
    docs = [tokens(t) or [""] for t in titles]
    n = len(docs)
    idx = {w: i for i, w in enumerate(dict.fromkeys([w for t in docs for w in t]))}
    lengths = np.array([len(t) for t in docs])
    a = np.array([idx[w] for t in docs for w in t])
    start = lengths.cumsum() - lengths
    sim = (
        process.cdist(terms, list(idx), scorer=fuzz.ratio, dtype=np.float32, workers=1)
        * 0.01
    )
    # Числа и короткие обозначения единиц измерения должны совпадать полностью.
    for i, w in enumerate(terms):
        if w.isdigit() or len(w) < 3:
            sim[i] = sim[i] > 0.999
    sim = np.where(sim >= 0.6, sim**2.5, 0)
    best = np.maximum.reduceat(sim[:, a], start, axis=1)
    top = best.max(axis=1)
    # Вес слова зависит от того, насколько оно помогает различить объявления.
    cnt = (best > 0.8).sum(axis=1)
    idf = np.log((n + 1) / (cnt + 1)) + 0.1
    mass = idf @ best
    cost = lengths / (0.1 + lengths.mean())
    z = (best - best.mean(1, keepdims=True)) / (best.std(1, keepdims=True) + 0.1)
    importance = (top**2) * idf
    qn = sum(importance) + 0.01
    lead = (z * importance[:, None]).sum(axis=0) / qn
    tt = sim.max(axis=0)[a]
    nmatch = np.add.reduceat(tt, start)
    return np.column_stack(
        [
            mass / (0.5 + 0.5 * cost),
            lead,
            best[0] - best[0].mean(),
            nmatch / (lengths + len(terms)),
            nmatch,
        ]
    )


def features(d):
    c = pl.col
    rows = d.group_by("search_id", maintain_order=True).agg(
        c("query").first(), c("title")
    )
    names = ["bm", "lead", "first", "dice", "nmatch"]
    arr = np.concatenate([intent(q, t) for _, q, t in rows.iter_rows()]).astype(
        "float32"
    )
    g = "g"
    x = pl.DataFrame(arr, schema=names, orient="row").with_columns(
        d["search_id"].rle_id().alias(g),
        d["price"].clip(0).log1p().alias("cost"),
        d["pctr"].clip(1e-4, 1).log().alias("lctr"),
        d["price_vs_user_logcat_median_7d"].abs().alias("gap"),
    )
    x = x.with_columns(
        *[
            (c(k) - c(k).mean().over(g)).alias(k + "_delta")
            for k in ["bm", "dice", "nmatch"]
        ]
    )
    # Оцениваем типичную цену среди близких предложений в выдаче.
    x = x.with_columns(
        (c("bm_delta") + c("dice_delta") + 0.4 * c("lead")).clip(-2, 2).alias("text")
    )
    x = x.with_columns(
        (c("text") + c("lctr") - 0.35 * c("gap").fill_null(0).clip(0, 2.5)).alias(
            "joint"
        )
    )
    u = c("joint")
    typical = c("cost").filter(u >= u.quantile(0.8)).median().over(g)
    return (
        x.select(
            "first",
            "nmatch_delta",
            (c("lead").rank("average").over(g) / pl.len().over(g)).alias("lead_rank"),
            (c("cost") - typical).abs().alias("joint_dist"),
        )
        .cast(pl.Float32)
        .select(pl.all().name.prefix("int_"))
    )
