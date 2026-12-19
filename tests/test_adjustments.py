"""Детерминированные проверки двух поправок к базовой модели."""

import numpy as np
import polars as pl
from src.rerank.feedback import feedback
from src.rerank.title_prior import fit_prior, predict_prior
from src.features.vocab import tokens


def test_local():
    rows = pl.DataFrame(
        {
            "search_id": ["a", "a", "a", "b"],
            "query": ["телефон"] * 3 + [""],
            "title": ["Телефон 64", "Телефон 128", None, ""],
            "price": [5000, 4800, 4800, 120],
            "item_age_days": [3.5, 3.55, 20.0, 2.0],
        }
    )
    p = np.array([0.6, 0.2, 0.1, 17.0])
    a = feedback(rows, p)
    assert a[-1] == 0 and np.isfinite(a).all()
    # Другие выдачи и общий сдвиг логитов не должны менять поправку.
    np.testing.assert_allclose(a[:3], feedback(rows.head(3), p[:3] + 50), atol=1e-10)
    perm = [1, 2, 0, 3]
    np.testing.assert_allclose(feedback(rows[perm], p[perm]), a[perm], atol=1e-7)
    bad = [0, 3, 1, 2]
    try:
        feedback(rows[bad], p[bad])
    except ValueError:
        pass
    else:
        raise AssertionError("Accepted non-contiguous result groups")


def test_prior():
    rows = pl.DataFrame(
        {"query": ["телефон", "телефон"], "title": ["Телефон 64 64", "Телефон 128"]}
    )
    x = np.zeros((2, 2))
    prior = fit_prior(rows, x, np.array([2]), np.array([1.0, 0.0]), np.ones(2))
    # При одинаковых контрольных признаках ожидаемый выигрыш каждого объявления равен 1/2.
    assert set(prior) == {"64", "128"}
    np.testing.assert_allclose(predict_prior(prior, rows), [0.5 / 10.5, -0.5 / 10.5])
    other = pl.DataFrame({"query": ["телефон", "64"], "title": ["Телефон 256", "64"]})
    before = prior.copy()
    np.testing.assert_array_equal(predict_prior(prior, other), [0.0, 0.0])
    assert prior == before
    assert tokens("Айфон 17") == tokens("iPhone 17")


if __name__ == "__main__":
    test_local()
    test_prior()
    print("Within-search feedback and title prior tests passed")
