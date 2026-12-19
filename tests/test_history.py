"""Проверка сопоставления, центрирования, ограничения значений, точности ключей и временных границ."""

import numpy as np
import polars as pl
from src.rerank.history import search_prior


def main():
    old = pl.DataFrame(
        dict(
            day=[0, 0, 1, 1, 8, 8],
            search_id=["a", "a", "b", "b", "f", "f"],
            item_id=["x", "y", "x", "y", "x", "z"],
            query=["книги"] * 6,
            pctr=[0.4, 0.1, 0.4, 0.1, 0.01, 0.9],
            target=[0, 3, 1, 0, 0, 0],
        )
    )
    current = pl.DataFrame(
        dict(
            search_id=["h", "h", "k"],
            item_id=["x", "z", "x"],
            query=["книги", "книги", "телефоны"],
            pctr=[0.1, 0.1, 0.5],
        )
    )
    expected = [np.log(3) + np.log(2), 0, 0]
    np.testing.assert_allclose(search_prior(old, current, 1), expected)
    np.testing.assert_allclose(
        search_prior(old.head(4).drop("target"), current, 1), expected
    )
    np.testing.assert_allclose(search_prior(old, current, 0), [2 * np.log(2), 0, 0])
    np.testing.assert_allclose(
        search_prior(old, current[[2, 0, 1]], 1), np.asarray(expected)[[2, 0, 1]]
    )
    np.testing.assert_allclose(search_prior(old, current, -1), 0)
    np.testing.assert_allclose(
        search_prior(pl.concat([old, old]), current, 1), [1.1 + np.log(2), 0, 0]
    )
    print("Exposure history tests passed")


if __name__ == "__main__":
    main()
