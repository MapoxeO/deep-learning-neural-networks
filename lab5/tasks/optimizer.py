from dataclasses import dataclass

import numpy as np


@dataclass
class OptimizerResult:
	optimal_variable: np.ndarray
	optimal_value: float
	iterations: int


def gradient(function, weights, eps=1e-6):
	grad = np.empty_like(weights, dtype=float)
	for i, delta in enumerate(eps * np.eye(len(weights))):
		grad[i] = (function(weights + delta) - function(weights - delta)) / (2 * eps)
	return grad


def mini_batches(X, Y, batch_size, rng):
	if batch_size >= len(X):
		yield X, Y
		return

	indices = rng.permutation(len(X))
	for start in range(0, len(X), batch_size):
		batch = indices[start:start + batch_size]
		yield X[batch], Y[batch]


def gradient_descent(opt, weights, grad):
	return weights - opt.lr * grad(weights)


def moment(opt, weights, grad):
	opt.m = opt.beta * opt.m + grad(weights)
	return weights - opt.lr * opt.m


def nesterov_moment(opt, weights, grad):
	shifted = weights - opt.lr * opt.beta * opt.m
	opt.m = opt.beta * opt.m + grad(shifted)
	return weights - opt.lr * opt.m


def adam(opt, weights, grad):
	g = grad(weights)
	opt.t += 1
	opt.m = opt.beta * opt.m + (1 - opt.beta) * g
	opt.v = opt.beta2 * opt.v + (1 - opt.beta2) * g ** 2
	m_hat = opt.m / (1 - opt.beta ** opt.t)
	v_hat = opt.v / (1 - opt.beta2 ** opt.t)
	return weights - opt.lr * m_hat / (np.sqrt(v_hat) + opt.eps)


class Optimizer:
	def __init__(self, method=gradient_descent, lr=0.01, eps_grad=1e-6,
				 beta=0.9, beta2=0.999, eps=1e-8):
		if lr <= 0 or eps_grad <= 0 or eps <= 0 or not (0 <= beta < 1 and 0 <= beta2 < 1):
			raise ValueError('Invalid optimizer parameters')
		self.method = method
		self.lr = lr
		self.eps_grad = eps_grad
		self.beta = beta
		self.beta2 = beta2
		self.eps = eps
		self.reset()

	def reset(self):
		self.m = 0.0
		self.v = 0.0
		self.t = 0

	def step(self, weights, objective):
		def grad(point):
			return gradient(objective, point, self.eps_grad)

		return self.method(self, weights, grad)


class Model:
	def __init__(self, init_weights, func, loss):
		self.weights = np.array(init_weights, dtype=float, copy=True)
		self.func = func
		self.loss = loss

	def predict(self, X):
		return self.func(X, self.weights)

	def train(self, X, Y, optimizer=None, maxit=1000, batch_size=None, seed=0, delta_stop=None):
		if batch_size is None:
			batch_size = len(X)
		if len(X) != len(Y) or not len(X) or batch_size < 1 or maxit < 1:
			raise ValueError('Check sample sizes, batch size and epoch count')

		if optimizer is None:
			optimizer = Optimizer()
		optimizer.reset()
		rng = np.random.default_rng(seed)
		prev_loss = np.inf

		for epoch in range(1, maxit + 1):
			for Xb, Yb in mini_batches(X, Y, batch_size, rng):
				def objective(w):
					return self.loss(Yb, self.func(Xb, w), w)

				self.weights = optimizer.step(self.weights, objective)

			loss = float(self.loss(Y, self.predict(X), self.weights))
			if not np.isfinite(loss):
				raise FloatingPointError(f'Non-finite loss at epoch {epoch}')
			if delta_stop is not None and abs(prev_loss - loss) < delta_stop:
				break
			prev_loss = loss

		return OptimizerResult(self.weights.copy(), loss, epoch)
