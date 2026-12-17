import matplotlib.pyplot as plt

from .experiments import BATCH_SIZE, load_data, plot_batches, plot_models, run_experiments, save_plot


def solve():
	X, Y = load_data()
	results = run_experiments(X, Y, ['SGD'])
	fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
	plot_batches(axes[0], results, 'SGD', len(X), relative=True)
	plot_models(axes[1], X, Y, results, 'SGD', BATCH_SIZE)
	save_plot(fig, 3)
