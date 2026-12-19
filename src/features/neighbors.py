"""Сравнение похожих объявлений по тексту, цене и pCTR."""

import numpy as np
import polars as pl
from rapidfuzz import process, fuzz
from src.features.vocab import tokens


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1.0e-6)


def average(w, v):
    return (w @ v) / np.maximum(w.sum(axis=1), 1.0e-6)


def neighbors(q, titles, prices, ctr):
    # Строим символьные триграммы нормализованных слов. IDF считаем в пределах выдачи.
    texts = [" ".join(tokens(s)) for s in [q, *titles]]
    n = len(titles)
    vocab = {}

    def grams(t):
        t = " " + t + " "
        return sorted(
            set(vocab.setdefault(t[j : j + 3], len(vocab)) for j in range(len(t) - 2))
        )

    sets = [grams(t) for t in texts]
    x = np.zeros((n + 1, len(vocab)), dtype=np.float32)
    for k, s in enumerate(sets):
        x[k, s] = 1.0
    freq = x[1:].sum(axis=0)
    idf = np.log((n + 1) / (freq + 1)) + 0.12
    length = x[1:].sum(axis=1)
    covered = x[1:] @ (x[0] * idf)
    bm = covered / (0.35 + 0.65 * (length + 1) / (length.mean() + 1))
    vn = unit(x * np.sqrt(idf))
    cosine = vn[1:] @ vn[0]
    sim = vn[1:] @ vn[1:].T
    words = [" ".join(sorted(t.split())) for t in texts]
    edit = (
        process.cdist(words, words, scorer=fuzz.ratio, dtype=np.float32, workers=1)
        / 100.0
    )

    sim = sim * 0.6 + 0.4 * edit[1:, 1:]
    np.fill_diagonal(sim, 0)
    price = np.log1p(np.maximum(prices, 0))
    p = np.log(np.maximum(ctr, 0.0001))
    near = (sim + 0.02) ** 4
    price_kernel = (1 - np.eye(n)) * np.exp(
        -4 * np.abs(price[:, None] - price[None, :])
    )
    return np.column_stack(
        [bm, sim.mean(axis=1), average(price_kernel, cosine), average(near, np.exp(p))]
    )


def features(d):
    c = pl.col
    groups = d.group_by("search_id", maintain_order=True).agg(
        c("query").first(), c("title"), c("price"), c("pctr")
    )
    names = ["bm", "mean", "cost_cos", "pmean"]
    data = np.concatenate([neighbors(*row[1:]) for row in groups.iter_rows()]).astype(
        "float32"
    )
    x = pl.DataFrame(data, schema=names, orient="row").with_columns(
        d["search_id"].rle_id().alias("g")
    )
    x = x.with_columns(
        *[(c(k) - c(k).mean().over("g")).alias(k + "_delta") for k in ["bm", "mean"]]
    )
    return x.select("cost_cos", "pmean", "bm_delta", "mean_delta").select(
        pl.all().name.prefix("near_")
    )
