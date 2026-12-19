"""Проверка поправок по характеристикам товара внутри одной выдачи."""

import numpy as np
import polars as pl
from src.rerank.attributes import adjust, adjustments


def run_tests():
    assert adjust(None, None, 10) == 0
    assert adjust("черная", "Чёрная", 27) == -0.20
    assert adjust("летний", "зимний", 10) == -0.20
    assert adjust("халат 48", "халат 46-50", 27) == -0.16
    assert adjust("48", "46-50", 10) == 0
    assert adjust("iphone 13", "Айфон 15", 10) == -0.20
    assert adjust("iphone 13", "Айфон 13", 10) == 0
    assert adjust("шины R15", "шины р16", 10) == -0.20
    assert adjust("SSD 1 ТБ", "SSD 1024 gb", 10) == 0
    assert adjust("1 ТБ", "1024 gb", 10) == 0
    assert adjust("1 ТБ", "128 gb", 10) == -0.20
    rows = pl.DataFrame(
        dict(query=["белый", "ботинки 43", ""], title=["белая", "ботинки 43", None])
    )
    cats = pl.Series([10, 27, 10])
    delta = adjustments(rows, cats)
    np.testing.assert_array_equal(delta, [-0.20, -0.16, 0])
    order = [2, 0, 1]
    changed = rows.with_columns(
        pl.lit("irrelevant").alias("item_id"), pl.lit(3).alias("target")
    )
    np.testing.assert_array_equal(
        adjustments(changed[order], cats[order]), delta[order]
    )
    print("Attribute correction tests passed")


if __name__ == "__main__":
    run_tests()
