"""Проверка хронологии, одновременных показов, неполной истории и весов выдачи."""
import numpy as np
import polars as pl
from src.rerank.exposure import delays, penalty


def test():
    inf = np.inf
    rows = pl.DataFrame({
        "day": [1, 1, 1, 1, 2, 1, 1, 1, 1, 1],
        "item_id": list("aaaaabaaaa"),
        "query": ["x", "x", "x", "x", "x", "x", "y", "x", "x", "x"],
        "location_id": [1, 1, 1, 1, 1, 1, 1, 2, 1, 1],
        "item_age_days": np.array([90, 0, 90, 150, 200, 130, 160, 160, np.nan, 240]) / 86400,
        "target": [1, 0, 0, 1, 0, 3, 1, 0, 3, 1],
    })
    got = delays(rows)
    np.testing.assert_allclose(got, [90, inf, 90, 60, inf, inf, inf, inf, inf, 90])
    np.testing.assert_allclose(delays(rows.reverse())[::-1], got)
    np.testing.assert_allclose(delays(rows.drop("target")), got)
    np.testing.assert_allclose(delays(rows.head(3)), got[:3])
    np.testing.assert_allclose(delays(rows.head(9)), got[:9])
    seen = np.arange(10) == 1
    np.testing.assert_allclose(delays(rows, references=seen)[[0, 2, 3, 9]], [90, 90, 150, 240])
    lag = np.array([30, 29, 1801, inf, 1800, 60, 29, inf, 50, 100, inf])
    np.testing.assert_allclose(penalty([4, 4, 3], lag), [0.8, 0, 0, 0, 0.3, 0.3, 0, 0, 0, 0, 0])
    print("Strict exposure order, null age, ties, labels and list weights passed")
    from src.rerank.exposure import exposure_history, refresh_penalty
    # Сверяем с прямым поиском по времени, включая совпадения и пропуски в истории.
    # Показы в тот же момент и позже исключаем.
    rng = np.random.default_rng(42)
    ages = rng.integers(0, 100, size=360) * 7 / 86400
    ids = rng.integers(0, 7, size=ages.size)
    ref = rng.random(ages.size) < 0.6
    frame = pl.DataFrame({
        "day": 3, "item_id": ids, "item_age_days": ages,
        "location_id": 1, "query": "q",
    })
    for mask in (None, ref):
        immediate, earlier = exposure_history(frame, references=mask)
        eligible = np.ones(len(ids), bool) if mask is None else mask
        for i in range(len(ages)):
            dt = (ages[i] - ages[(ids == ids[i]) & eligible]) * 86400
            assert immediate[i] == np.min(dt[dt > 0], initial=np.inf)
            assert earlier[i] == np.min(dt[dt >= 30], initial=np.inf)
    np.testing.assert_array_equal(
        refresh_penalty(np.array([8, 29, 30, 12, 4]), np.array([300, 1800, 60, 1801, inf])),
        [.75, .75, 0, 0, 0],
    )
    print("Refresh window and sampled history checks passed")


if __name__ == "__main__":
    test()
