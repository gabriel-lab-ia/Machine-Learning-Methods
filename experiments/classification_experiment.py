from __future__ import annotations


COMMANDS = [
    ("Logistic Regression", "python models/logistic_regression.py"),
    ("Advanced Logistic Regression", "python models/logistic_regression2.py"),
    ("K-Nearest Neighbors", "python models/knn.py"),
    ("Gaussian Naive Bayes", "python models/naive_bayes.py"),
    ("Support Vector Machine", "python models/svm.py"),
]


def main() -> None:
    """Print safe classification experiment commands."""

    print("Classification experiments are executed as standalone scripts:")
    for name, command in COMMANDS:
        print(f"- {name}: {command}")


if __name__ == "__main__":
    main()
