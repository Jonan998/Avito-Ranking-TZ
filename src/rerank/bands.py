"""Поиск двух обособленных групп pCTR в одной выдаче."""

import numpy as np


def detect(sizes, pctr):
    """Делим кандидатов текущей выдачи по порогу между двумя пиками распределения."""
    sizes = np.asarray(sizes, dtype=np.int64)
    p = np.asarray(pctr, dtype=np.float64)
    if sizes.ndim != 1 or np.any(sizes <= 0) or p.shape != (sizes.sum(),):
        raise ValueError("Invalid group sizes")
    if not np.all(np.isfinite(p)):
        raise ValueError("Nonfinite pCTR")
    start = sizes.cumsum() - sizes
    high = p >= 0.16
    count = np.add.reduceat(high, start)
    low_count = sizes - count
    lower_mean = np.add.reduceat(p * ~high, start) / np.maximum(low_count, 1)
    upper_mean = np.add.reduceat(p * high, start) / np.maximum(count, 1)
    lower_max = np.maximum.reduceat(np.where(high, -np.inf, p), start)
    upper_min = np.minimum.reduceat(np.where(high, p, np.inf), start)
    mixed = (
        (count > 0) & (low_count > 0)
        & (lower_mean < 0.115) & (upper_mean > 0.215)
        & (upper_min - lower_max > 0.055)
    )
    return mixed, high


def penalty(sizes, pctr, category):
    """Постоянная поправка сохраняет порядок объявлений внутри каждой группы."""
    mixed, high = detect(sizes, pctr)
    category = np.asarray(category)
    if category.shape != high.shape:
        raise ValueError("One category per row required")
    # Категории определены по данным дня 0 без меток в band_report.py.
    allowed = np.isin(category, [5, 6, 10])
    return (np.repeat(mixed, sizes) & high & allowed).astype(np.float64)


if __name__ == "__main__":
    g = np.array([4, 2, 2, 1, 2, 2])
    p = np.array([.25, .06, .33, .09, .04, .27, .14, .18, .28, .25, .30, .04, .07])
    c = np.repeat([10, 27, 5, 6, 5, 10], g)
    expected = np.array([1., 0, 1, 0] + [0.] * 9)
    np.testing.assert_array_equal(penalty(g, p, c), expected)
    np.testing.assert_array_equal(penalty(g[::-1], p[::-1], c[::-1]), expected[::-1])
    np.testing.assert_array_equal(penalty([4], p[:4], c[:4]), expected[:4])
    np.testing.assert_array_equal(penalty([2], [.01, .31], [6, 6]), [0, 1])
    with np.testing.assert_raises(ValueError):
        penalty([2], [.1, np.nan], [5, 5])
    print("Band detection and group independence tests passed")
