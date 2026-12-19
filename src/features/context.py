"""Сравнение текста с другими объявлениями и ранее просмотренными товарами."""

import numpy as np
import polars as pl
from rapidfuzz import fuzz
from src.features.textmatch import tokenize
from collections import Counter
from math import log

c = pl.col


def grams(s):
    return set(zip(s, s[1:], s[2:]))


def group(query, titles, seen):
    q = "".join(tokenize(query))
    qg = grams(q)
    strings = ["".join(tokenize(t)) for t in titles]
    gs = [grams(s) for s in strings]
    counts = Counter(g for row in gs for g in row)
    w = {g: log((len(gs) + 1) / (counts[g] + 1)) + 0.1 for g in sorted(qg)}
    mass = sum(w.values()) or 1
    prior = [k for k, v in enumerate(seen) if v]
    for i, (s, g) in enumerate(zip(strings, gs)):
        matches = qg & g
        yield (
            len(matches) / max(1, len(qg)),
            len(matches) / max(1, len(g)),
            sum(w[x] for x in sorted(matches)) / mass,
            sum(counts[x] for x in g) / max(1, len(g) * len(gs)),
            fuzz.ratio(q, s),
            fuzz.partial_ratio(q, s),
            max((fuzz.ratio(s, strings[j]) for j in prior if j != i), default=np.nan),
        )


def context(d):
    rows = d.group_by("search_id", maintain_order=True).agg(
        c("query").first(), c("title"), c("user_item_views_7d")
    )
    arr = np.array(
        [r for _, q, t, v in rows.iter_rows() for r in group(q, t, v)], dtype=np.float32
    )
    names = [
        "recall3",
        "precision3",
        "rare3",
        "density3",
        "compact",
        "substring",
        "seen_similarity",
    ]
    x = pl.DataFrame(arr, schema=names, orient="row").with_columns(
        d["search_id"].rle_id().alias("g")
    )
    x = x.with_columns(
        *[(c(k) - c(k).mean().over("g")).alias(k + "_rel") for k in names[:-1]]
    )
    cost = c("price").clip(0).log1p()
    seen = c("user_item_views_7d") > 0
    p = c("pctr")
    g = "search_id"
    extra = d.select(
        (cost - cost.filter(seen).median().over(g)).abs().alias("seen_price_gap"),
        (cost - cost.sort_by(p, descending=True).head(5).median().over(g))
        .abs()
        .alias("price_top5"),
        (cost - cost.sort_by(p, descending=True).head(5).median().over(g)).alias(
            "price_vs_top5"
        ),
        (p - p.sort(descending=True).head(5).mean().over(g)).alias("ctr_vs_top5"),
        (p - p.sort(descending=True).head(10).min().over(g)).alias("ctr_vs_cut"),
        (p.rank("average").over(g) / pl.len().over(g)).alias("ctr_pct"),
        (c("item_age_days").rank("average").over(g) / pl.len().over(g)).alias(
            "age_pct"
        ),
        (cost.rank("average").over(g) / pl.len().over(g)).alias("price_pct"),
        (cost - cost.mean().over(g)).alias("cost_centered"),
        (c("item_age_days") < 1).sum().over(g).alias("fresh_count"),
    )
    return x.drop("g").hstack(extra.cast(pl.Float32))
