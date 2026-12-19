"""Попарное сравнение по времени. Каждая выдача входит в основную оценку один раз."""

import numpy as np
import polars as pl
import sys
from src.ensemble import predict
from src.metric import evaluate
from src.models import split


def comparison(name, estimates):
    _, va, _, sizes, y, _, days = split(name)
    if np.any(np.maximum.reduceat(y[va], sizes.cumsum() - sizes) <= 0):
        raise ValueError("Unexpected empty search in the evaluation set")
    by_search = days[va][sizes.cumsum() - sizes].astype(int)
    scores = {k: evaluate(sizes, y[va], r) for k, r in estimates.items()}
    for day in np.unique(by_search):
        mask = by_search == day
        print(
            f"{name} day {day}   n={mask.sum():5d}   "
            + "  ".join(f"{key}={s[mask].mean():.8f}" for key, s in scores.items())
        )
    return scores


def summarize(scores):
    old = scores["v10"]
    print(f"n={len(old)}   v10={old.mean():.8f}")
    for tag, sc in scores.items():
        if tag == "v10":
            continue
        diff = sc - old
        se = diff.std(ddof=1) / len(diff) ** 0.5
        print(
            f"{tag:10s} {sc.mean():.8f}   difference={diff.mean():+.8f}  paired SE={se:.8f}"
        )


def query_diagnostics(scores):
    """При оценке неопределённости объединяем одинаковые тексты запросов в один кластер."""
    rows = pl.read_parquet("train_rows.parquet", columns=["query"])["query"].fill_null(
        ""
    )
    phrases = []
    for name in ("check", "dev"):
        _, va, _, sizes, *_ = split(name)
        queries = rows.filter(va).gather(sizes.cumsum() - sizes)
        phrases.extend(
            " ".join(q.casefold().replace("ё", "е").split()) for q in queries
        )
    _, group, counts = np.unique(phrases, return_inverse=True, return_counts=True)
    n_groups = len(counts)
    print(f"Normalized queries={n_groups}, searches={len(phrases)}")
    for baseline in ("v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15"):
        diff = scores["v16"] - scores[baseline]
        change = np.bincount(group, weights=diff)
        centered = change - counts * diff.mean()
        cluster_se = (
            np.sqrt(n_groups / (n_groups - 1) * np.sum(centered**2)) / len(diff)
            if n_groups > 1
            else np.nan
        )
        print(
            f"v16 vs {baseline}  delta={diff.mean():+.8f}  query cluster SE={cluster_se:.8f}  "
            f"equal-query delta={np.mean(change/counts):+.8f}  "
            f"wins={sum(diff>0)} losses={sum(diff<0)} ties={sum(diff==0)}"
        )


def by_history(scores):
    """У каждой выдачи одинаковый вес. Разбиение на группы нужно только для диагностики."""
    seen = (
        pl.read_parquet("positive.parquet", columns=["user_item_views_7d"])[
            "user_item_views_7d"
        ]
        .fill_null(0)
        .to_numpy()
    )
    masks = []
    for name in ("check", "dev"):
        _, va, _, sizes, *_ = split(name)
        masks.append(np.maximum.reduceat(seen[va], sizes.cumsum() - sizes) > 0)
    previous = np.concatenate(masks)
    for label, mask in (("unseen", ~previous), ("seen", previous)):
        if mask.any():
            print(
                f"{label} searches={mask.sum()} "
                + " ".join(
                    f"{tag}={scores[tag][mask].mean():.8f}"
                    for tag in ("v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16")
                )
            )


def report(get):
    first, second = get("check"), get("dev")
    np.savez("check_validation.npz", v11=first["v11"], v10=first["v10"], v15=first["v15"])
    np.savez("dev_validation.npz", v11=second["v11"], v10=second["v10"], v15=second["v15"])
    check = comparison("check", first)
    dev = comparison("dev", second)
    print("Days 2 to 4, once per search")
    pooled = {k: np.concatenate([check[k], dev[k]]) for k in check}
    summarize(pooled)
    query_diagnostics(pooled)
    by_history(pooled)
    print("Day 4 with an extra training day, excluded from the aggregate")
    summarize(comparison("later", get("later")))
    print("Day 4 with training on day 0 only, excluded from the aggregate")
    summarize(comparison("gap", get("gap")))


if __name__ == "__main__":
    report(lambda name: predict(name, ablation="--ablation" in sys.argv))
