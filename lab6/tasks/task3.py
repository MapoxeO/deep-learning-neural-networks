from decimal import Decimal, localcontext

import matplotlib.pyplot as plt
import numpy as np

from .common import save_plot, softmax


def jacobian(y):
    products = np.outer(y, y)
    np.fill_diagonal(products, 0)
    return np.diag(products.sum(axis=1)) - products


def central_difference(z):
    def probabilities(values):
        exps = [(v - max(values)).exp() for v in values]
        total = sum(exps)
        return [v / total for v in exps]

    with localcontext() as ctx:
        ctx.prec = 110
        h = Decimal('1e-20')
        values = [Decimal(str(v)) for v in z]
        columns = []
        for j in range(len(values)):
            plus, minus = values.copy(), values.copy()
            plus[j] += h
            minus[j] -= h
            columns.append([(a - b) / (2 * h)
                            for a, b in zip(probabilities(plus), probabilities(minus))])
        return np.array(columns, dtype=float).T


def solve():
    z = np.array([-3, 1, 100, 5, -1])
    y = softmax(z)
    jac = jacobian(y)
    reference = central_difference(z)
    np.testing.assert_allclose(jac, reference, rtol=1e-13, atol=0)
    print('softmax(z) =', y)
    print('Матрица производных:')
    for row in jac:
        print(' '.join(f'{v: .6e}' for v in row))
    print(f'Максимальная относительная ошибка: {np.max(abs(jac / reference - 1)):.3e}')

    fig, ax = plt.subplots(figsize=(8, 5), layout='constrained')
    magnitude = np.log10(np.abs(jac))
    im = ax.imshow(magnitude, cmap='Blues', vmin=-90, vmax=-38, aspect='auto')
    fig.colorbar(im, ax=ax, label=r'$\log_{10}|\partial y_i / \partial z_j|$')
    for (i, j), value in np.ndenumerate(jac):
        ax.text(j, i, f'{value:.3e}', ha='center', va='center',
                color='white' if magnitude[i, j] > -60 else 'black')
    ax.set_xticks(range(5), labels=[f'$z_{i}$' for i in range(1, 6)])
    ax.set_yticks(range(5), labels=[f'$y_{i}$' for i in range(1, 6)])
    ax.set_title('Частные производные softmax')
    save_plot(fig, 3)
