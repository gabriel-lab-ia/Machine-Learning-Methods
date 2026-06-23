# Machine Learning Methods
<img width="1672" height="941" alt="ChatGPT Image 23 de jun  de 2026, 16_11_11" src="https://github.com/user-attachments/assets/0c4034fa-bbdd-49f6-b8ce-e3f5c0ba9b64" />

## Overview

Machine Learning Methods is a modular Python laboratory for studying classical machine learning workflows. The repository contains supervised and unsupervised learning experiments with synthetic educational datasets, industrial-style scenarios, model evaluation, hyperparameter search, operational metrics, visual analysis, and persisted artifacts.

The project is intended for learning and engineering practice. It does not claim to use real production, clinical, or industrial data.

## Implemented Algorithms

The repository currently includes implementations or experiment scripts for:

- Linear Regression
- Logistic Regression for industrial failure classification
- K-Nearest Neighbors
- K-means clustering for turbine operating regimes
- Gaussian Naive Bayes
- Support Vector Machines
- Decision Tree, Random Forest, and Neural Network modules for lightweight reusable examples

Some modules generate metrics, CSV outputs, plots, or serialized models under `artifacts/`.

## Industrial Experiments

The industrial experiments model educational scenarios such as machine failure prediction and turbine regime clustering. They use synthetic data to demonstrate:

- feature scaling and train/test splitting;
- model selection and hyperparameter tuning;
- decision-threshold analysis;
- false-positive and false-negative operational costs;
- cluster validation and PCA visualization;
- model persistence with Joblib.

These examples are suitable for technical demonstration and study, not for real operational decision-making.

## Repository Structure

```text
.
├── artifacts/        Generated CSVs, metrics, images, and model files
├── data/             Optional location for future datasets
├── experiments/      Lightweight experiment launchers and guidance
├── models/           Model implementations and standalone experiments
├── tests/            Pytest checks for safe utility behavior
├── utils/            Reusable data loading, preprocessing, and metrics helpers
├── visualizations/   Plotting scripts for generated artifacts
├── main.py           Safe command index for available experiments
├── pyproject.toml    Project metadata and dependencies
└── uv.lock           Locked dependency resolution
```

## Environment Setup

This project uses `uv`.

```bash
uv sync
```

Activate the virtual environment on Linux or macOS:

```bash
source .venv/bin/activate
```

Or run commands directly through the environment Python:

```bash
.venv/bin/python main.py --list
```

## Running the Models

List available commands:

```bash
python main.py --list
```

Run individual modules directly when you want to execute an experiment:

```bash
python models/linear_regression.py
python models/logistic_regression.py
python models/logistic_regression2.py
python models/knn.py
python models/kmeans.py
python models/naive_bayes.py
python models/svm.py
python visualizations/plot_turbine_kmeans_pca.py
```

The experiment launcher modules under `experiments/` provide lightweight guidance without training all models automatically.

## Generated Artifacts

The `artifacts/` directory may contain:

- CSV reports with predictions, thresholds, centroids, projections, and class statistics;
- PNG visualizations such as PCA cluster plots;
- JSON metrics summaries;
- `.joblib` files with persisted trained models.

Existing artifacts are part of the demonstration state and should not be overwritten casually.

## Evaluation Metrics

Depending on the model family, the project uses metrics such as:

- MAE, MSE, RMSE, and R2 for regression;
- accuracy, balanced accuracy, precision, recall, specificity, F1, ROC AUC, MCC, log loss, and Brier score for classification;
- confusion matrices and operational cost estimates for industrial classification;
- inertia, silhouette score, Calinski-Harabasz, Davies-Bouldin, and adjusted Rand index for clustering.

## Project Scope

The repository is scoped as an educational and engineering portfolio project. It demonstrates implementation structure, reproducible experiments, metric reporting, and artifact generation using Python, NumPy, Pandas, Matplotlib, Scikit-learn, and Joblib.

## Limitations

- Current datasets are synthetic and educational.
- Results should not be interpreted as validated real-world industrial performance.
- Some experiment scripts can perform hyperparameter searches and should be run intentionally.
- Persisted artifacts may depend on the exact dependency versions in `uv.lock`.
- No license file was found in the repository, so no license is asserted here.

## Roadmap

- Add a formal license file if the project is intended for public reuse.
- Expand tests around reusable utility modules and small deterministic model examples.
- Document artifact regeneration commands and expected outputs.
- Add dataset schemas for future non-sensitive CSV inputs.
- Consider CI checks for formatting, tests, and documentation links.

## Author

Gabriel Duarte

Organization / GitHub: `gabriel-lab-ia`
