from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .optimizer import Model, Optimizer, adam, gradient_descent, nesterov_moment


LAB_DIR = Path(__file__).resolve().parents[1]
IMGS_DIR = LAB_DIR / 'imgs'
EPOCHS = 1000
PENALTY = 0.1
BATCH_SIZE = 4


def linear(x, w):
	return w[0] + w[1] * x


def quadratic(x, w):
	return w[0] + w[1] * x + w[2] * x ** 2


def relu(x):
	return np.maximum(0, x)


def network(x, w):
	return relu(w[0] + w[1] * relu(w[2] + w[3] * x) + w[4] * relu(w[5] + w[6] * x))


MODELS = {
	'Прямая': (linear, [0, 0]),
	'Парабола': (quadratic, [0, 0, 0]),
	'ReLU': (network, [0.5, 0.5, 0.1, 1, -0.5, -0.8, 1]),
}

METHODS = {
	'GD': (gradient_descent, 0.01),
	'SGD': (gradient_descent, 0.01),
	'Нестеров': (nesterov_moment, 0.002),
	'Adam': (adam, 0.005),
}


def load_data():
	return np.loadtxt(LAB_DIR / 'data/task2.csv', delimiter=',', skiprows=1, unpack=True)


def least_squares_loss(y, predicted, w, penalty=0):
	error = np.sum((y - predicted) ** 2)
	return error + penalty * (w @ w)


def run_experiments(X, Y, methods, penalty=0, batch_sizes=None):
	if batch_sizes is None:
		batch_sizes = range(1, len(X) + 1)

	def loss(y, predicted, w):
		return least_squares_loss(y, predicted, w, penalty * len(y) / len(Y))

	results = {}
	print(f'λ = {penalty}, эпох: {EPOCHS}')
	print('Метод      Модель      B       SSE    ||w||²         L')
	for method in methods:
		algorithm, lr = METHODS[method]
		optimizer = Optimizer(algorithm, lr=lr)
		for name, (func, initial) in MODELS.items():
			for size in ([len(X)] if method == 'GD' else batch_sizes):
				model = Model(initial, func, loss)
				result = model.train(X, Y, optimizer, maxit=EPOCHS, batch_size=size)
				w = result.optimal_variable
				sse = least_squares_loss(Y, model.predict(X), w)
				results[method, name, size] = result
				print(f'{method:10} {name:9} {size:3} {sse:9.6f} {w @ w:9.6f} {result.optimal_value:9.6f}')
				if method == 'GD':
					print('w =', np.round(w, 6))
	return results


def plot_curve(ax, x, func, result, label, style='-', data=None):
	w = result.optimal_variable
	label += rf', $\mathcal{{L}} = {result.optimal_value:#.4g}$'
	if data is not None:
		X, Y = data
		sse = least_squares_loss(Y, func(X, w), w)
		label += f', SSE = {sse:#.4g}'
	ax.plot(x, func(x, w), style, label=label)


def plot_models(ax, X, Y, results, method, size):
	x = np.linspace(X.min(), X.max(), 400)
	ax.scatter(X, Y, label='Выборка', color='black', s=22, zorder=3)
	for name, (func, _) in MODELS.items():
		plot_curve(ax, x, func, results[method, name, size], name)
	ax.set(xlabel='x', ylabel='y', title=f'{method}, размер батча {size}')
	ax.grid(alpha=0.3)
	ax.legend()


def plot_batches(ax, results, method, n, relative=False):
	sizes = range(1, n + 1)
	for name in MODELS:
		values = [results[method, name, size].optimal_value for size in sizes]
		if relative:
			values = 100 * (np.array(values) / values[-1] - 1)
		ax.plot(sizes, values, marker='o', markersize=4, label=name)
	ylabel = 'Изменение SSE к полному батчу, %' if relative else 'Сумма квадратов ошибок'
	ax.set(xlabel='Размер батча', ylabel=ylabel, title=method, xticks=sizes)
	ax.grid(alpha=0.3)
	ax.legend()


def save_plot(fig, task):
	IMGS_DIR.mkdir(exist_ok=True)
	fig.tight_layout()
	fig.savefig(IMGS_DIR / f'task{task}.pdf')
	plt.close(fig)
