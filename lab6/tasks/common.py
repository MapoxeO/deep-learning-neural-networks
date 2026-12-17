from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def softmax(z):
    exp = np.exp(z - np.max(z, axis=0, keepdims=True))
    return exp / exp.sum(axis=0, keepdims=True)


def save_plot(fig, task):
    folder = Path(__file__).resolve().parents[1] / 'imgs'
    folder.mkdir(exist_ok=True)
    fig.savefig(folder / f'task{task}.pdf', bbox_inches='tight')
    plt.close(fig)
