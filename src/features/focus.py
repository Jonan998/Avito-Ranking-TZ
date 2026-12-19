"""Сравниваем объявление с другими предложениями по тем же ключевым словам в одной выдаче."""

from collections import Counter
import numpy as np
import polars as pl
from src.features.matching import words
from math import log

c = pl.col


def token_features(query, titles):
    # Учитываем каждую основу слова один раз. Номера моделей сохраняем целиком.
    terms = list(dict.fromkeys(w[:4] if not w.isdigit() else w for w in words(query)))
    titles = [
        list(dict.fromkeys(w[:4] if not w.isdigit() else w for w in words(t)))
        for t in titles
    ]
    n = len(titles)
    freq = Counter(t for title in titles for t in title)
    mass = {w: log(1 + (n - freq[w] + 0.5) / (freq[w] + 0.5)) for w in terms}
    query_words = set(terms)
    query_numbers = {int(w) for w in terms if w.isdigit() and len(w) < 12}
    avg = sum(map(len, titles)) / n or 1
    for t in titles:
        common = [w for w in terms if w in t]
        rarity = sum(mass[w] for w in common)
        extra = [w for w in t if w not in query_words]
        head = t[0] if t else ""
        nums = [int(w) for w in t if w.isdigit() and len(w) < 12]
        distance = min(
            (abs(a - b) for a in nums for b in query_numbers), default=np.nan
        )
        yield (
            rarity * 2.2 / (1 + 1.2 * (0.25 + 0.75 * len(t) / avg)),
            len(common) / (len(t) or 1),
            len(common) / (len(terms) or 1),
            len(t) / avg,
            sum(freq[w] for w in extra) / (n * (len(extra) or 1)),
            max((freq[w] for w in extra), default=0) / n,
            float(head in query_words),
            freq[head] / n,
            float(bool(terms) and terms[0] in t),
            float(bool(terms) and terms[-1] in t),
            distance,
            float(
                any(w.isdigit() and w not in query_words for w in t)
                and len(query_numbers) > 0
            ),
            sum((freq[w] / n) for w in common),
            " ".join(common),
        )


def focus(d):
    rows = d.group_by("search_id", maintain_order=True).agg(
        c("query").first(), c("title")
    )
    names = [
        "bm25",
        "prec4",
        "rec4",
        "rel_len",
        "extra_typical",
        "extra_popular",
        "head_match",
        "head_freq",
        "first_term",
        "last_term",
        "num_dist",
        "conflict",
        "mass",
        "covered",
    ]
    x = pl.DataFrame(
        [r for _, q, t in rows.iter_rows() for r in token_features(q, t)],
        schema={k: pl.Float32 if k != "covered" else pl.String for k in names},
        orient="row",
    )
    g = "g"
    same = [g, "covered"]
    x = x.with_columns(
        d["search_id"].rle_id().alias(g),
        d["price"].clip(0).log1p().alias("cost"),
        d["pctr"].alias("p"),
        d["price_vs_user_logcat_median_7d"].alias("user_price"),
        d["item_age_days"].clip(0).log1p().alias("age"),
    )
    price = c("cost")
    p = c("p")
    gap = c("user_price").abs()
    # Для LightGBM оставляем стандартизированную оценку на месте исходного столбца p.
    x = x.with_columns(
        *[
            (c(k) - c(k).mean().over(g)).alias(k + "_diff")
            for k in [
                "bm25",
                "rec4",
                "prec4",
                "head_match",
                "head_freq",
                "mass",
                "conflict",
                "first_term",
                "last_term",
            ]
        ],
        pl.len().over(same).alias("same_terms"),
        (p - p.mean().over(same)).alias("p_same"),
        (price - price.median().over(same)).alias("cost_same"),
        (price - price.median().over(same)).abs().alias("dev_same"),
        (p.rank("average").over(same) / pl.len().over(same)).alias("p_pct_same"),
        (c("age") - c("age").median().over(same)).alias("age_same"),
        (p - p.median().over(g))
        / (p.quantile(0.75).over(g) - p.quantile(0.25).over(g) + 0.0001),
        (gap - gap.mean().over(g)).alias("budget_gap_centered"),
        (gap / (gap.median().over(g) + 0.01)).alias("budget_ratio"),
        (c("user_price").rank("average").over(g) / pl.len().over(g)).alias(
            "user_price_pct"
        ),
        (gap.sort().head(3).mean().over(g) - gap).alias("budget_top3"),
        (price - price.filter(p > p.mean()).mean().over(g))
        .abs()
        .alias("ctr_price_dist"),
        (p.rank("average", descending=True).over(g)).alias("pos")
    )
    # В двух последних сравнениях используем исходную шкалу pCTR.
    x = x.rename({"p": "p_robust"}).with_columns(d["pctr"].alias("p"))
    x = x.with_columns(
        (p - p.sort(descending=True).head(3).min().over(g)).alias("vs3"),
        (
            p
            - p.sort(descending=True)
            .shift(1)
            .gather(c("pos").cast(pl.Int64) - 1)
            .over(g)
        ).alias("step"),
    )
    return x.drop(g, "covered", "cost", "p", "age", "user_price", "pos").cast(
        pl.Float32
    )
