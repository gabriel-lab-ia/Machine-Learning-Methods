from __future__ import annotations


COMMANDS = [
    ("Linear Regression", "python models/linear_regression.py"),
]


def main() -> None:
    """Print safe regression experiment commands."""

    print("Regression experiments are executed as standalone scripts:")
    for name, command in COMMANDS:
        print(f"- {name}: {command}")


if __name__ == "__main__":
    main()
