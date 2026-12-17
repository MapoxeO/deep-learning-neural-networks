import argparse
from importlib import import_module


def main():
    parser = argparse.ArgumentParser(description='Самовнимание и производные softmax')
    parser.add_argument('tasks', nargs='*', type=int, metavar='N', help='Номера задач от 1 до 3')
    args = parser.parse_args()
    if any(n not in (1, 2, 3) for n in args.tasks):
        parser.error('Номер задачи должен быть от 1 до 3')
    for n in args.tasks or (1, 2, 3):
        print(f'\nЗадача {n}')
        import_module(f'tasks.task{n}').solve()


if __name__ == '__main__':
    main()
