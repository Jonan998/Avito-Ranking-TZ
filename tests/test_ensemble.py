"""Проверка отбора признаков, порядка событий и нормализации по выдачам."""

import numpy as np
import polars as pl
from src.ensemble import zscore, price_change, blend, select_indices


def run_tests():
    g = np.array([1, 2, 2, 3])
    x = np.array([8.0, 1.0, 1.0, -11.0, -2.0, 1.0, 5.0, 4.0])
    y = zscore(g, x)
    np.testing.assert_allclose(y[:5], [0.0, 0.0, 0.0, -1.0, 1.0])
    np.testing.assert_allclose(y[5:], zscore(np.array([3]), x[5:]))
    np.testing.assert_allclose(blend(g, x, -x), 0.5 * y)
    np.testing.assert_allclose(zscore(g, x), zscore(g, x * 3 + 12))
    np.testing.assert_array_equal(select_indices(np.zeros(175)), np.arange(125))
    np.testing.assert_array_equal(select_indices(np.arange(175)), np.arange(50, 175))

    past = pl.DataFrame(
        {
            "item_id": ["a", "a", "b", "a"],
            "day": [0, 1, 2, 4],
            "price": [200, 198, 100, 1000],
        }
    )
    current = pl.DataFrame(
        {"item_id": ["b", "a", "c", "a"], "price": [50, 99, 42, 399]}
    )
    got = price_change(past, current, 1)
    np.testing.assert_allclose(got, [0, 0.65 * np.log(2), 0, -0.65 * np.log(2)])
    np.testing.assert_array_equal(got, price_change(past.head(2), current, 1))
    print("Group normalization, gain selection and past price tests passed")


if __name__ == "__main__":
    run_tests()
