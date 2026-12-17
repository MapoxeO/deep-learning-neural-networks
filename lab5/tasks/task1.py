# TASK 1

import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from dataclasses import dataclass

__DEBUG__ = os.getenv('DEBUG', 'False').lower() in ('yes', 'true', '1')
IMGS_DIR = Path(__file__).resolve().parents[1] / 'imgs'
IMGS_DIR.mkdir(parents=True, exist_ok=True)


@dataclass
class OptimizerResult:
	optimal_x: float
	optimal_y: float
	iterations: int

def f(x):
	return 1 - 0.5 * np.exp(-10 * (x - 0.65) ** 2) - 0.45 * np.exp(-50 * (x - 0.35) ** 2)

def golden_value_opt(function, ax: float, bx: float, cx: float, tol=1e-3, max_iter=1000) -> OptimizerResult:
	if not(hasattr(golden_value_opt, 'R') and hasattr(golden_value_opt, 'C')):
		golden_value_opt.R = (np.sqrt(5) - 1) / 2
		golden_value_opt.C = 1 - golden_value_opt.R

	x0, x3 = ax, cx
	if abs(cx-bx) > abs(bx-ax):
		x1 = bx
		x2 = bx + golden_value_opt.C * (cx - bx)
	else:
		x2 = bx
		x1 = bx - golden_value_opt.C * (bx - ax)

	f1, f2 = function(x1), function(x2)
	iterations = 0
	while abs(x3 - x0) > tol * (abs(x1) + abs(x2)):
		iterations += 1
		if f2 < f1:
			x0, x1, x2 = x1, x2, golden_value_opt.R * x2 + golden_value_opt.C * x3
			f1, f2, = f2, function(x2)
		else:
			x3, x2, x1 = x2, x1, golden_value_opt.R * x1 + golden_value_opt.C * x0
			f2, f1, = f1, function(x1)
		if iterations >= max_iter:
			print('Warning! Reached maximum amount of iterations. Convergence may not be guaranteed.')
			break

	if f1 < f2:
		xmin = x1
		fmin = f1
	else:
		xmin = x2
		fmin = f2

	result = OptimizerResult(xmin, fmin, iterations)

	return result

def brent_opt(function, ax: float, bx: float, cx: float, tol=1e-3, max_iter=1000) -> OptimizerResult:
	if not(hasattr(brent_opt, 'CGOLD') and hasattr(brent_opt, 'ZEPS')):
		brent_opt.ZEPS = sys.float_info.epsilon * 1.0e-3
		brent_opt.CGOLD = (3 - np.sqrt(5)) / 2

	a, b = min(ax, cx), max(ax, cx)
	x = w = v = bx
	fw = fv = fx = function(x)
	d = e = 0
	iterations = 0
	xmin, fmin = x, fx
	while True:
		iterations += 1
		xm = 0.5 * (a + b)
		tol1 = tol * abs(x) + brent_opt.ZEPS
		tol2 = 2.0 * tol1
		if abs(x - xm) <= (tol2 - 0.5 * (b - a)):
			fmin = fx
			xmin = x
			break
		if abs(e) > tol1:
			r = (x - w) * (fx - fv)
			q = (x - v) * (fx - fw)
			p = (x - v) * q - (x - w) * r
			q = 2.0 * (q - r)
			if q > 0:
				p = -p
			q = abs(q)
			etemp = e
			e = d
			if (abs(p) >= abs(0.5 * q * etemp)) \
				or (p <= q * (a - x)) \
				or (p >= q * (b - x)):
				e = (a - x) if x >= xm else (b - x)
				d = brent_opt.CGOLD * e
			else:
				d = p / q
				u = x + d
				if (u - a < tol2) or (b - u < tol2):
					d = np.copysign(tol1, xm - x) # MAYBE COPY SIGN
		else:
			e = (a - x) if x >= xm else (b - x)
			d = brent_opt.CGOLD * e

		u = (x + d) if abs(d) >= tol1 else (x + np.copysign(tol1, d)) # MAYBE COPY SIGN
		fu = function(u)

		if fu <= fx:
			if u >= x:
				a = x
			else:
				b = x
			v, w, x = w, x, u
			fv, fw, fx = fw, fx, fu
		else:
			if u < x:
				a = u
			else:
				b = u
			if (fu <= fw) or (w == x):
				v, w = w, u
				fv, fw = fw, fu
			elif (fu <= fv) or (v == x) or (v == w):
				v, fv = u, fu

		if iterations >= max_iter:
			print('Warning! Reached maximum amount of iterations. Convergence may not be guaranteed.')
			break

	result = OptimizerResult(xmin, fmin, iterations)
	return result


def plot():
	X = np.linspace(-0.25, 1.55, 250)
	Y = f(X)

	plt.figure(figsize=(12, 10))
	plt.plot(X, Y, label=r'$f(x) = 1 - 0.5 e^{-10(x-0.65)^2} -0.45 e^{-50(x-0.35)^2}$')

	plt.xlabel(r'$x$')
	plt.ylabel(r'$y$')
	plt.title(r'График функции $f(x)$', fontsize=18)
	plt.grid(alpha=0.6)
	plt.tight_layout()
	plt.legend(loc='lower right', fontsize=15)
	if __DEBUG__:
		plt.show()
	else:
		plt.savefig(IMGS_DIR / 'task1.pdf')
	plt.close()

def solve():
	plot()
	print(golden_value_opt(f, 0.1, 0.5, 1.0, tol=1e-12))
	print(brent_opt(f, 0.1, 0.5, 1.0, tol=1e-12))