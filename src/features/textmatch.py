"""Оценка соответствия текста запросу с повышенным весом редких слов в выдаче."""

from collections import Counter
from math import log
import re
import numpy as np
import polars as pl
from rapidfuzz import fuzz

word = re.compile("[a-zа-я]+|[0-9]+")


def tokenize(s):
    return word.findall((s or "").lower().replace("ё", "е"))


def lexical(query, titles):
    terms = tokenize(query)
    q = " ".join(terms)
    words = set(terms)
    stems = {w[:4] for w in terms}
    numbers = {w for w in terms if w.isdigit()}
    titles = [tokenize(t) for t in titles]
    sets = [{w[:4] for w in t} for t in titles]
    df = Counter(w for s in sets for w in s)
    weights = {w: log((len(titles) + 1) / (1 + df[w])) + 0.2 for w in sorted(stems)}
    denom = sum(weights.values()) or 1
    for t, s in zip(titles, sets):
        title = " ".join(t)
        ts = set(t)
        yield (
            fuzz.ratio(q, title),
            fuzz.token_sort_ratio(q, title),
            fuzz.partial_ratio(q, title),
            len(words & ts) / max(len(words | ts), 1),
            len(numbers - ts),
            len(stems & s) / max(len(stems), 1),
            sum(weights[w] for w in sorted(stems & s)) / denom,
            sum(df[w] for w in sorted(s)) / (len(titles) * max(1, len(s))),
            len(s - stems),
            len(t) - len(ts),
        )


def add_text(d):
    rows = d.group_by("search_id", maintain_order=True).agg(
        pl.col("query").first(), pl.col("title")
    )
    columns = [
        "edit",
        "sorted_edit",
        "partial",
        "jaccard",
        "unmatched_numbers",
        "term_recall",
        "rare_match",
        "typical",
        "unrelated",
        "repeats",
    ]
    records = np.array(
        [
            r
            for q, t in rows.select("query", "title").iter_rows()
            for r in lexical(q, t)
        ],
        dtype=np.float32,
    )
    x = pl.DataFrame(records, schema=columns, orient="row").with_columns(
        d["search_id"].rle_id().alias("g")
    )
    return x.with_columns(
        *[
            (pl.col(k) - pl.col(k).mean().over("g")).alias(k + "_diff")
            for k in [
                "rare_match",
                "partial",
                "sorted_edit",
                "unmatched_numbers",
                "typical",
            ]
        ]
    ).drop("g")
