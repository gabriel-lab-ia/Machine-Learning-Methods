from __future__ import annotations

import argparse


EXPERIMENTS = [
    ("linear-regression", "python models/linear_regression.py"),
    ("logistic-regression", "python models/logistic_regression.py"),
    ("logistic-regression-advanced", "python models/logistic_regression2.py"),
    ("knn", "python models/knn.py"),
    ("kmeans", "python models/kmeans.py"),
    ("naive-bayes", "python models/naive_bayes.py"),
    ("svm", "python models/svm.py"),
    ("turbine-pca-plot", "python visualizations/plot_turbine_kmeans_pca.py"),
]


def print_experiments() -> None:
    """Display available standalone experiment commands."""

    print("Available machine learning experiments:")
    for name, command in EXPERIMENTS:
        print(f"- {name}: {command}")


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line parser."""

    parser = argparse.ArgumentParser(
        description="Safe entrypoint for the machine-learning-methods repository."
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List available experiment commands without running them.",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.list:
        print_experiments()
        return

    parser.print_help()


if __name__ == "__main__":
    main()
