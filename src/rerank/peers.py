"""Спрос внутри выдачи и давность просмотров, известные в момент показа."""

import numpy as np
import polars as pl
from src.rerank.feedback import lexical_kernel


def peer_signal(query, titles, prices, pctr):
    """Ядерная регрессия pCTR со сглаживанием к среднему по текущей выдаче."""
    p = np.asarray(pctr, dtype=np.float64)
    if p.ndim != 1 or len(p) != len(titles) or len(prices) != len(titles):
        raise ValueError("Mismatched lengths")
    if not np.isfinite(p).all():
        raise ValueError("Missing or non-finite pCTR")
    if len(p) < 2:
        return np.zeros(len(p))
    price = np.log1p(np.maximum(prices, 0))
    distance = np.abs(price[:, None] - price[None, :])
    # Диагональ матрицы сходства нулевая. Полное совпадение при одинаковой цене
    # получает вес 1. Большая разница цен снижает вес.
    similarity = lexical_kernel(query, titles)
    weights = similarity**4 * np.exp(-3.0 * distance)
    return (weights @ (p - p.mean())) / (weights.sum(axis=1) + 0.06)


def peer_adjustment(rows, pctr):
    if len(rows) != len(pctr):
        raise ValueError("One pCTR per candidate is required")
    c = pl.col
    grouped = (
        rows.select("search_id", "query", "title", "price")
        .with_columns(pl.Series("pctr", pctr))
        .group_by("search_id", maintain_order=True)
        .agg(c("query").first(), c("title"), c("price"), c("pctr"))
    )
    if len(grouped) != rows["search_id"].rle().len():
        raise ValueError("Non-contiguous result groups")
    out = np.empty(len(rows), dtype=float)
    start = 0
    for _, q, t, cost, p in grouped.iter_rows():
        end = start + len(t)
        out[start:end] = peer_signal(q, t, cost, p)
        start = end
    return 1.2 * out


def revisit_adjustment(views, hours):
    """Используем только историю, доступную на момент показа."""
    n = np.asarray(views, dtype=np.float64)
    t = np.asarray(hours, dtype=np.float64)
    if n.shape != t.shape or n.ndim != 1:
        raise ValueError("One view count and one recency per row are required")
    valid = np.isfinite(n) & np.isfinite(t) & (n > 0) & (t >= 0)
    out = np.zeros_like(n)
    out[valid] = 0.30 * np.minimum(n[valid], 2.0) * np.exp2(-t[valid] / 96.0)
    return out
