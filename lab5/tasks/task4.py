import matplotlib.pyplot as plt

from .experiments import BATCH_SIZE, load_data, plot_batches, plot_models, run_experiments, save_plot


def solve():
	X, Y = load_data()
	methods = ['Нестеров', 'Adam']
	results = run_experiments(X, Y, methods)
	fig, axes = plt.subplots(2, 2, figsize=(12, 8))
	for row, method in zip(axes, methods):
		plot_batches(row[0], results, method, len(X))
		plot_models(row[1], X, Y, results, method, BATCH_SIZE)
	save_plot(fig, 4)
