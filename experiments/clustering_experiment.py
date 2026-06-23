from __future__ import annotations


COMMANDS = [
    ("K-means turbine regimes", "python models/kmeans.py"),
    ("PCA cluster visualization", "python visualizations/plot_turbine_kmeans_pca.py"),
]


def main() -> None:
    """Print safe clustering experiment commands."""

    print("Clustering experiments are executed as standalone scripts:")
    for name, command in COMMANDS:
        print(f"- {name}: {command}")


if __name__ == "__main__":
    main()
