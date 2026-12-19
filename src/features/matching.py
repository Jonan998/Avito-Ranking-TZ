"""Сопоставление заголовка с запросом. Статистика каждой выдачи считается отдельно."""

from collections import Counter
from functools import lru_cache
from math import log
import re
import numpy as np
import polars as pl
from rapidfuzz.fuzz import ratio

TRANSLIT = str.maketrans(
    dict(
        zip(
            "абвгдеёжзийклмнопрстуфхцчшщъыьэюя",
            "a b v g d e e zh z i i k l m n o p r s t u f h ts ch sh sh _ y _ e yu ya".split(),
        )
    )
)
PATTERN = re.compile("[a-zа-яё]+|[0-9]+")
C = pl.col


@lru_cache(80000)
def latin(token):
    return token.translate(TRANSLIT).replace("_", "")


def words(s):
    return [latin(w) for w in PATTERN.findall((s or "").lower()) if latin(w)]


def affinity(q, t):
    if q == t:
        return 1.0
    if q.isdigit() or t.isdigit() or min(len(q), len(t)) <= 2:
        return 0.0
    # Снижаем сходство разных слов, сохраняя вес длинных общих префиксов.
    sim = ratio(q, t) / 100
    if q[:4] == t[:4]:
        sim = max(sim, 0.88)
    return sim**3 if sim >= 0.58 else 0.0


def match(query, titles):
    terms = list(dict.fromkeys(words(query))) or [""]
    texts = [words(t) for t in titles]
    vocab = {w for text in texts for w in text}
    sims = [{w: affinity(q, w) for w in vocab} for q in terms]
    freq = Counter(w for text in texts for w in set(text))
    n = len(texts)
    rarity = {w: log((n + 1) / (freq[w] + 1)) + 0.25 for w in vocab}
    target = "".join(terms)
    idf = [log((n + 1) / (freq[w] + 1)) + 0.25 for w in terms]
    total = sum(idf)
    peak = {w: max(s[w] for s in sims) for w in vocab}
    for text in texts:
        covers = [max(map(s.__getitem__, text), default=0.0) for s in sims]
        exact = [i for i, w in enumerate(terms) if w in text]
        positions = [text.index(terms[i]) for i in exact]
        other = sum(rarity[w] * (1 - peak[w]) for w in text)
        yield (
            sum(covers) / len(terms),
            min(covers),
            sum(a * b for a, b in zip(idf, covers)) / total,
            sum(peak[w] for w in text) / max(1, len(text)),
            sum(idf[i] for i in exact) / total,
            other,
            min(positions, default=99),
            max(positions) - min(positions) + 1 - len(positions) if positions else 99,
            sum(a > b for a, b in zip(positions, positions[1:])),
            float(bool(target) and target in "".join(text)),
            sum(peak[w] for w in text[:2]),
            sum(peak[w] for w in text[:1]),
            sum(w.isdigit() and w not in terms for w in text),
            sum(w in terms and w.isdigit() for w in text),
            sum(len(w) for w in text if w not in terms),
        )


def matching(d):
    rows = d.group_by("search_id", maintain_order=True).agg(
        C("query").first(), C("title")
    )
    names = [
        "soft",
        "weakest",
        "rare_soft",
        "precision_soft",
        "translit_match",
        "noise",
        "first_hit",
        "span_gaps",
        "inversions",
        "literal_latin",
        "front2",
        "front1",
        "other_numbers",
        "right_numbers",
        "unmatched_len",
    ]
    arr = np.array(
        [row for _, query, titles in rows.iter_rows() for row in match(query, titles)],
        dtype="float32",
    )
    g = "g"
    x = pl.DataFrame(arr, schema=names, orient="row").with_columns(
        d["search_id"].rle_id().alias(g)
    )
    x = x.with_columns(
        *[
            (C(k) - C(k).mean().over(g)).alias(k + "_delta")
            for k in [
                "soft",
                "weakest",
                "rare_soft",
                "precision_soft",
                "translit_match",
                "noise",
                "front2",
                "right_numbers",
                "other_numbers",
            ]
        ]
    )
    x = x.with_columns(
        d["pctr"].alias("p"),
        d["price"].clip(0).log1p().alias("lp"),
        d["price_vs_user_logcat_median_7d"].abs().alias("budget_dist"),
        d["item_age_days"].clip(0).log1p().alias("a"),
    )
    x = x.with_columns((C("rare_soft") + 0.2 * C("precision_soft")).alias("rel"))
    cost = C("lp")
    p = C("p")
    rel = C("rel")
    best_cost = cost.filter(rel >= rel.quantile(0.8)).median().over(g)
    dev = cost - cost.median().over(g)
    x = x.with_columns(
        (rel - rel.max().over(g)).alias("relevance_gap"),
        (rel.rank("average").over(g) / pl.len().over(g)).alias("rel_percentile"),
        (cost - best_cost).alias("cost_vs_match"),
        (cost - best_cost).abs().alias("cost_vs_match_abs"),
        (p - p.filter(rel >= rel.quantile(0.8)).mean().over(g)).alias("p_vs_match"),
        (dev / (dev.abs().median().over(g) + 0.05)).alias("robust_price"),
        (C("budget_dist") - C("budget_dist").median().over(g)).alias("budget_dev"),
        (C("a") - C("a").filter(rel >= rel.quantile(0.8)).median().over(g)).alias(
            "age_vs_match"
        ),
        (C("a") - C("a").filter(p >= p.quantile(0.8)).median().over(g)).alias(
            "age_vs_top"
        ),
        (p.clip(0.0001, 1).log() - p.clip(0.0001, 1).log().mean().over(g)).alias(
            "ctr_log_delta"
        ),
    )
    return x.drop(g, "p", "lp", "budget_dist", "a").cast(pl.Float32)
