import matplotlib.pyplot as plt

from .experiments import load_data, plot_models, run_experiments, save_plot


def solve():
	X, Y = load_data()
	results = run_experiments(X, Y, ['GD'])
	fig, ax = plt.subplots(figsize=(8, 5))
	plot_models(ax, X, Y, results, 'GD', len(X))
	save_plot(fig, 2)
