import matplotlib.pyplot as plt
import numpy as np

from .common import save_plot


def parameter_counts(d, n, hidden=None):
    width = d * n
    if hidden is None:
        hidden = width
    projections = 3 * d * (d + 1)
    mlp = hidden * (width + 1) + width * (hidden + 1)
    return projections, mlp


def solve():
    d = 64
    sizes = 2 ** np.arange(9)
    attention, mlp = parameter_counts(d, sizes)
    print(f'D = {d}, H = DN')
    print('   N     Q, K, V    Элементов A     Перцептрон')
    for n, count in zip(sizes, mlp):
        print(f'{n:4} {attention:11} {n*n:14} {count:14}')

    fig, ax = plt.subplots(figsize=(8, 4.5), layout='constrained')
    ax.set_xscale('log', base=2)
    ax.set_yscale('log')
    ax.plot(sizes, mlp, 'o-', label='Перцептрон, H = DN')
    ax.axhline(attention, color='tab:orange', label='Самовнимание (Q, K, V)')
    ax.set_xticks(sizes, labels=sizes)
    ax.set(xlabel='Число входных векторов N', ylabel='Обучаемые параметры',
           title=f'Число параметров при D = {d}')
    ax.grid(alpha=0.25)
    ax.legend()
    save_plot(fig, 1)
