from itertools import permutations

import matplotlib.pyplot as plt
import numpy as np

from .common import save_plot, softmax


def self_attention(x, projections):
    q, k, v = (w @ x + b for w, b in projections)
    a = softmax(k.T @ q / np.sqrt(q.shape[0]))
    return v @ a, a


def solve():
    d, n = 3, 4
    rng = np.random.default_rng(42)
    x = rng.normal(size=(d, n))
    projections = [(rng.normal(size=(d, d)) / np.sqrt(d), rng.normal(size=(d, 1)))
                   for _ in range(3)]
    y, a = self_attention(x, projections)
    np.testing.assert_allclose(a.sum(axis=0), 1)
    errors = []
    for order in permutations(range(n)):
        p = np.eye(n)[:, order]
        yp, ap = self_attention(x @ p, projections)
        np.testing.assert_allclose(ap, p.T @ a @ p, rtol=0, atol=1e-12)
        np.testing.assert_allclose(yp, y @ p, rtol=0, atol=1e-12)
        errors.append(np.max(np.abs(yp - y @ p)))

    print(f'Проверено перестановок: {len(errors)}')
    print(f'Максимальная абсолютная ошибка: {max(errors):.3e}')
    order = [1, 3, 0, 2]
    p = np.eye(n)[:, order]
    yp, ap = self_attention(x @ p, projections)
    print('P =\n', p.astype(int))
    print('Sa(XP) =\n', yp)
    print('Sa(X)P =\n', y @ p)

    fig, axes = plt.subplots(1, 2, figsize=(8, 4), layout='constrained')
    for ax, matrix, indices, title in zip(axes, [a, ap], [range(n), order],
                                          ['A(X)', 'A(XP)']):
        ax.imshow(matrix, cmap='Blues', vmin=0, vmax=1)
        labels = [str(i + 1) for i in indices]
        ax.set_xticks(range(n), labels=labels)
        ax.set_yticks(range(n), labels=labels)
        ax.set(xlabel='Запрос', ylabel='Ключ', title=title)
        for (i, j), value in np.ndenumerate(matrix):
            ax.text(j, i, f'{value:.3f}', ha='center', va='center',
                    color='white' if value > 0.55 else 'black')
    save_plot(fig, 2)
