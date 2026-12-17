import matplotlib.pyplot as plt
import numpy as np

from .experiments import BATCH_SIZE, METHODS, MODELS, PENALTY, load_data, plot_curve, run_experiments, save_plot


def solve():
	X, Y = load_data()
	results = run_experiments(X, Y, METHODS, penalty=PENALTY)
	baseline = run_experiments(X, Y, METHODS, batch_sizes=[BATCH_SIZE])

	fig, axes = plt.subplots(len(METHODS), len(MODELS), figsize=(14, 11), sharex=True, sharey=True)
	x = np.linspace(X.min(), X.max(), 400)
	for row, method in zip(axes, METHODS):
		size = len(X) if method == 'GD' else BATCH_SIZE
		for ax, (name, (func, _)) in zip(row, MODELS.items()):
			key = method, name, size
			ax.scatter(X, Y, color='black', s=14, zorder=3)
			plot_curve(ax, x, func, baseline[key], 'Без штрафа', '--', data=(X, Y))
			plot_curve(ax, x, func, results[key], f'λ = {PENALTY}', data=(X, Y))
			ax.legend(loc='upper left', fontsize=8, handlelength=1.5)
			ax.set_title(f'{method}, B = {size} · {name}')
			ax.grid(alpha=0.3)
		row[0].set_ylabel('y')
	axes[0, 0].set_ylim(top=2.1)
	for ax in axes[-1]:
		ax.set_xlabel('x')
	save_plot(fig, 5)
