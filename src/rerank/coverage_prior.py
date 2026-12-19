"""Оценка связей между словами по прошлым показам и сравнение ближайших аналогов."""

from collections import Counter, defaultdict
from functools import lru_cache
import math
import numpy as np
import polars as pl
from src.features.vocab import tokens
from src.rerank.feedback import lexical_kernel


def coverage(past, rows, last_day):
    """Для каждого слова запроса находим самую сильную связь со словами заголовка и берём минимум этих оценок."""
    tok = lru_cache(maxsize=120000)(tokens)
    counts_q, counts_t = Counter(), Counter()
    pairs = defaultdict(Counter)
    n = 0
    for q, t in (
        past.filter(pl.col("day") <= last_day)
        .select("query", "title")
        .drop_nulls()
        .iter_rows()
    ):
        a, b = tok(q), tok(t)
        counts_q.update(a)
        counts_t.update(b)
        for word in a:
            pairs[word].update(b)
        n += 1
    if n == 0:
        return np.zeros(len(rows), dtype=np.float32)

    @lru_cache(maxsize=300000)
    def lift(x, y):
        expected = counts_q[x] * counts_t[y] / n
        if not expected:
            return 0.0
        return math.log((pairs[x][y] + 4.0) / (expected + 4.0))

    def pair_score(q, t):
        a, b = tok(q), tok(t)
        if not a or not b:
            return 0.0
        return min(max(lift(x, y) for y in b) for x in a)

    result = np.fromiter(
        (pair_score(q, t) for q, t in rows.select("query", "title").iter_rows()),
        dtype=np.float32,
        count=len(rows),
    )
    lift.cache_clear()
    tok.cache_clear()
    return result


def competition(rows, power=4):
    """Сравнение вероятностей клика для похожих объявлений с почти одинаковой ценой."""
    c = pl.col
    groups = rows.group_by("search_id", maintain_order=True).agg(
        c("query").first(), c("title"), c("price"), c("pctr")
    )
    if len(groups) != rows["search_id"].rle().len():
        raise ValueError("Non-contiguous searches")
    result = np.zeros(len(rows))
    start = 0
    for _, q, t, p, r in groups.iter_rows():
        price = np.log1p(np.maximum(p, 0))
        close = np.abs(price[:, None] - price) < 0.02
        weights = lexical_kernel(q, t) ** power
        r = np.asarray(r, dtype=float)
        centered = (r - r.mean()) / 0.04
        result[start : start + len(t)] = ((weights * close) @ centered) / (
            weights.sum(1) + 0.15
        )
        start += len(t)
    return result


def adjust(scores, coverage_scores, competitors):
    return scores + 0.25 * (coverage_scores / 3.0) - 0.1 * competitors
