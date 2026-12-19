"""Базовый ансамбль, сравнения внутри выдачи и оценка заголовков по обучающим данным."""

import polars as pl
import numpy as np
from src.models import combine_v5, predictions, split, V5
from src.rerank.rerank import correction
from src.rerank.title_prior import fit_prior, predict_prior, controls
from src.rerank.feedback import feedback


def title_adjustment(name, train_rows, rows, x):
    tr, va, tg, vg, y, ideal, days = split(name)
    if name != "full" and np.max(days[tr]) + 1 >= np.min(days[va]):
        raise ValueError("Missing label maturation gap")
    prior = fit_prior(train_rows.filter(tr), x[tr], tg, y[tr], ideal[tr])
    return 0.30 * predict_prior(prior, rows)


def v5_scores(name):
    offset = correction("test" if name == "full" else "train")
    return combine_v5(predictions(name, V5)) + (
        offset if name == "full" else offset[split(name)[1]]
    )


def score(name):
    train_rows = pl.read_parquet("train_rows.parquet")
    rows = (
        pl.read_parquet("test_rows.parquet")
        if name == "full"
        else train_rows.filter(split(name)[1])
    )
    old = v5_scores(name)
    title = title_adjustment(name, train_rows, rows, controls())
    local = feedback(rows, old)
    return old, old + local + title
