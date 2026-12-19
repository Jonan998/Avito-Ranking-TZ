import numpy as np
from src.metric import evaluate, dcg
from src.base import list_objective

# Выдачу без действий пропускаем. При равенстве оценок сохраняем порядок идентификаторов.
sizes = np.array([2, 2, 3, 11])
y = np.array([0, 0, 1, 3, 0, 0, 1] + [0] * 10 + [3])
np.testing.assert_allclose(evaluate(sizes, y, y), [1, 1, 1])
d = 1 / np.log2(3)
np.testing.assert_allclose(
    evaluate(sizes, y, np.zeros(len(y))), [(1 + 3 * d) / (3 + d), 0.5, 0]
)
print("Metric tests passed")

# Сравниваем градиент с численной производной на двух непересекающихся выдачах.

sizes = np.array([3, 2])
labels = np.array([0.0, 1.0, 3.0, 1.0, 0.0])
ideal = np.repeat(dcg(sizes, labels, labels), sizes)
objective = list_objective(labels, sizes, ideal)
raw = np.array([-0.3, 0.9, 0.2, -0.1, 1.0])
grad, bound = objective(raw, None)
starts = sizes.cumsum() - sizes


def loss(z):
    prob = np.exp(z) / np.repeat(np.add.reduceat(np.exp(z), starts), sizes)
    return -np.dot(labels / ideal, np.log(prob))


step = 1e-6
num = np.array(
    [(loss(raw + e) - loss(raw - e)) / (2 * step) for e in np.eye(len(raw)) * step]
)
np.testing.assert_allclose(grad, num, atol=1e-8)
np.testing.assert_allclose(np.add.reduceat(grad, starts), 0, atol=1e-12)
np.testing.assert_allclose(
    grad, objective(raw + np.array([0, 0, 0, 4, 4]), None)[0], atol=1e-12
)
np.testing.assert_array_less(0, bound)
print("Objective tests passed")
