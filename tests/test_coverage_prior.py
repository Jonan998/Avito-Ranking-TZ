"""Проверка связей слов между днями и конкуренции внутри выдачи."""

import math
import polars as pl
import numpy as np
from src.rerank.coverage_prior import competition, coverage


def main():
    old = pl.DataFrame(
        dict(
            day=[0, 0, 0, 0, 1, 1],
            query=["мяч", "мяч", "клуб", "клуб", "мяч", None],
            title=["спорт", "спорт", "клуб", "клуб", "клуб", "спорт"],
        )
    )
    now = pl.DataFrame(
        dict(
            search_id=["a", "a", "b", "b"],
            query=["мяч", "мяч", "мяч", "мяч"],
            title=["спорт", "спорт", "клуб", None],
            price=[100, 101, 150, 150],
            pctr=[0.2, 0.1, 0.4, 0.4],
        )
    )
    expected = [math.log(6 / 5), math.log(6 / 5), math.log(4 / 5), 0.0]
    np.testing.assert_allclose(coverage(old, now, 0), expected)
    np.testing.assert_allclose(
        coverage(old.reverse().with_columns(target=pl.lit(3)), now, 0), expected
    )
    np.testing.assert_array_equal(coverage(old, now, -1), np.zeros(4))
    np.testing.assert_array_equal(
        coverage(old, now.with_columns(query=pl.lit("неизвестное")), 0), np.zeros(4)
    )
    x = competition(now)
    np.testing.assert_allclose(x, [-1.25 / 1.15, 1.25 / 1.15, 0.0, 0.0], rtol=1.0e-5)
    np.testing.assert_allclose(competition(now.reverse())[::-1], x)
    np.testing.assert_allclose(competition(now.head(2)), x[:2])
    np.testing.assert_array_equal(
        competition(now.head(2).with_columns(price=pl.Series([100, 300]))), np.zeros(2)
    )
    print("Association and competition tests passed")


if __name__ == "__main__":
    main()
