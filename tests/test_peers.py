"""Регрессионные тесты двух поправок версии v9."""

import numpy as np
import polars as pl
from src.rerank.peers import peer_signal, peer_adjustment, revisit_adjustment


def main():
    q = "телефон"
    names = ["телефон синий"] * 3
    prices = [100] * 3
    p = np.asarray([0.1, 0.5, 0.3])
    raw = peer_signal(q, names, prices, p)
    np.testing.assert_allclose(raw, (p.mean() - p) / 2.06, atol=1e-7)
    np.testing.assert_allclose(peer_signal(q, ["aaa", "bbb"], [1, 1], p[:2]), 0.0)
    np.testing.assert_allclose(peer_signal(q, names[:1], [20], p[:1]), 0.0)
    np.testing.assert_allclose(peer_signal(q, names, prices, [0.4] * 3), 0.0, atol=1e-8)
    close = peer_signal(q, names[:2], [10, 10], p[:2])
    far = peer_signal(q, names[:2], [10, 10000], p[:2])
    assert np.all(np.abs(far) < np.abs(close))
    rows = pl.DataFrame(
        dict(
            search_id=["a"] * 3 + ["b"],
            query=[q] * 4,
            title=names + ["телефон синий"],
            price=prices + [100],
            target=[1, 3, 0, 1],
        )
    )
    score = peer_adjustment(rows, np.r_[p, 0.99])
    np.testing.assert_allclose(score, np.r_[1.2 * raw, 0], atol=1e-7)
    perm = [2, 0, 1, 3]
    new = peer_adjustment(rows[perm].drop("target"), np.r_[p, 0.03][perm])
    np.testing.assert_allclose(new, score[perm], atol=1e-7)
    for action in (
        lambda: peer_signal(q, names, prices, [0.1, 0.2, np.nan]),
        lambda: peer_adjustment(rows, p),
        lambda: peer_adjustment(rows[[0, 3, 1, 2]], np.r_[p, 0.3]),
    ):
        try:
            action()
        except ValueError:
            continue
        raise AssertionError("Invalid input accepted")
    np.testing.assert_allclose(
        revisit_adjustment(
            [1, 2, 20, 1, 0, 3, 5, np.nan], [0, 0, 96, 192, 1, np.nan, -1, 5]
        ),
        [0.30, 0.60, 0.30, 0.075, 0, 0, 0, 0],
    )
    print("Peer and revisit adjustment tests passed")


if __name__ == "__main__":
    main()
