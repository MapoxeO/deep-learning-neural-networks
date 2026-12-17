import argparse
import importlib


def main():
	parser = argparse.ArgumentParser(description='Лабораторная работа 5')
	parser.add_argument('tasks', type=int, nargs='*', metavar='N', help='Номера задач от 1 до 5')
	args = parser.parse_args()
	for num in args.tasks or range(1, 6):
		if num not in range(1, 6):
			parser.error('Номер задачи должен быть от 1 до 5')
		print(f'{"=" * 25} Task {num} {"=" * 25}')
		module = importlib.import_module(f'tasks.task{num}')
		module.solve()


if __name__ == '__main__':
	main()
