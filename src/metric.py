import numpy as np


def dcg(sizes, y, scores):
    # Внутри группы строки отсортированы по item_id. При равных оценках сохраняем этот порядок.
    groups = np.repeat(np.arange(len(sizes)), sizes)
    order = np.lexsort((-scores, groups))
    pos = np.arange(len(y)) - np.repeat(sizes.cumsum() - sizes, sizes)
    weights = np.where(pos < 10, 1 / np.log2(2 + pos), 0)
    return np.bincount(groups, weights=weights * y[order])


def evaluate(sizes, y, scores):
    ideal = dcg(sizes, y, y)
    keep = ideal > 0
    return dcg(sizes, y, scores)[keep] / ideal[keep]
