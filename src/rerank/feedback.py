"""Пересчёт весов похожих предложений внутри выдачи без использования меток."""

import numpy as np
import polars as pl
from rapidfuzz import process, fuzz
from src.features.vocab import tokens


def lexical_kernel(query, titles):
    terms = [tokens(t) for t in titles]
    words = list(dict.fromkeys(w for doc in terms for w in doc))
    vocab = {w: i for i, w in enumerate(words)}
    ask = set(tokens(query))
    n = len(terms)
    # Снижаем вес слов из запроса. Остальные слова помогают различить похожие предложения.
    x = np.zeros((n, len(words)), dtype=np.float32)
    for i, doc in enumerate(terms):
        for w in doc:
            x[i, vocab[w]] = 1
    idf = np.log((n + 1) / (x.sum(0) + 1)) + 0.2
    idf *= np.array([0.3 if w in ask else 1 for w in words], dtype=np.float32)
    x *= np.sqrt(idf)
    x /= np.maximum(1e-4, np.linalg.norm(x, axis=1, keepdims=True))
    cosine = x @ x.T
    strings = [" ".join(sorted(t)) for t in terms]
    edit = (
        process.cdist(strings, strings, scorer=fuzz.ratio, dtype=np.float32, workers=1)
        * 0.01
    )
    kernel = (cosine + edit) * 0.5
    np.fill_diagonal(kernel, 0)
    return kernel


def local_adjustment(query, titles, prices, ages, scores):
    if len(scores) == 1:
        return np.zeros(1)
    prob = np.exp(scores - scores.max())
    prob /= prob.sum()
    cost = np.log1p(np.maximum(prices, 0))
    spread = cost[:, None] - cost[None, :]
    gap = np.abs(spread)
    sim = lexical_kernel(query, titles) * np.exp(-gap)

    # Сравниваем сумму вероятностей похожих объявлений с суммой при равномерном распределении.
    support = np.log((sim @ prob + 0.05) / (sim.mean(1) + 0.05))
    # Сравниваем близкие по цене предложения. Одинаковые цены дают нулевой вклад.
    cheaper = (np.sign(spread) * np.exp(-4 * gap)) @ prob
    # Исключаем само объявление. Вес соседних публикаций убывает с характерным временем в час.
    age = np.asarray(ages)
    dt = np.abs(age[:, None] - age[None, :])
    np.fill_diagonal(dt, np.inf)
    clustered = np.log1p(np.exp(-dt * 24).sum(1))
    return 0.30 * support - 0.20 * cheaper - 0.23 * clustered


def feedback(rows, scores):
    """Строки каждой выдачи идут подряд в том же порядке, что и оценки."""
    if (
        len(rows) != len(scores)
        or rows["search_id"].n_unique() != rows["search_id"].rle().len()
    ):
        raise ValueError("Require one score per row with contiguous searches")
    c = pl.col
    groups = rows.group_by("search_id", maintain_order=True).agg(
        c("query").first(), c("title"), c("price"), c("item_age_days")
    )
    out = np.empty_like(scores, dtype=np.float64)
    start = 0
    for _, q, t, price, age in groups.iter_rows():
        end = start + len(t)
        out[start:end] = local_adjustment(q, t, price, age, scores[start:end])
        start = end
    return out
