"""Поправка для заголовков, описывающих назначение товара."""

import numpy as np
import polars as pl


def correction(titles):
    """Предлог слабо влияет на оценку. Все кандидаты остаются в выдаче."""
    count = titles.fill_null("").str.count_matches(r"(?i)\bдля\b")
    return -0.12 * count.to_numpy().astype(np.float64)


if __name__ == "__main__":
    sample = pl.Series(["Чехол ДЛЯ телефона", "Для дома, для дачи", None,
                        "Кресло", "Дляшка", "Кофе (для турки)"])
    expected = np.array([-0.12, -0.24, 0, 0, 0, -0.12])
    np.testing.assert_array_equal(correction(sample), expected)
    np.testing.assert_array_equal(correction(sample.reverse()), expected[::-1])
