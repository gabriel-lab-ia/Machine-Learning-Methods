from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import joblib
import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int_]

FEATURE_NAMES = [
    "temperature_c",
    "vibration_mm_s",
    "pressure_bar",
    "electric_current_a",
    "operating_hours",
    "days_since_maintenance",
    "lubricant_level_pct",
    "rotation_speed_rpm",
]
TARGET_NAME = "machine_failure"


@dataclass(frozen=True, slots=True)
class CostConfiguration:
    false_negative_cost: float = 10_000.0
    false_positive_cost: float = 1_000.0

    def __post_init__(self) -> None:
        if self.false_negative_cost < 0 or self.false_positive_cost < 0:
            raise ValueError("Os custos de erro não podem ser negativos.")


@dataclass(frozen=True, slots=True)
class NaiveBayesMetrics:
    accuracy: float
    balanced_accuracy: float
    precision: float
    recall: float
    specificity: float
    f1: float
    roc_auc: float
    mcc: float
    log_loss: float
    brier_score: float
    operational_cost: float
    true_negatives: int
    false_positives: int
    false_negatives: int
    true_positives: int


class IndustrialGaussianNB:
    """Gaussian Naive Bayes com tuning, threshold operacional e persistência."""

    def __init__(self, random_state: int = 42) -> None:
        self.random_state = random_state
        self.pipeline = Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                ("naive_bayes", GaussianNB()),
            ]
        )
        self.search: GridSearchCV | None = None
        self.best_pipeline: Pipeline | None = None
        self.decision_threshold = 0.50
        self.is_trained = False

    def tune_and_train(
        self,
        x_train: FloatArray,
        y_train: IntArray,
        *,
        cv_splits: int = 5,
        n_jobs: int = 1,
        verbose: int = 0,
    ) -> None:
        x_train, y_train = self._validate_xy(x_train, y_train)
        class_counts = np.bincount(y_train, minlength=2)
        if int(class_counts.min()) < cv_splits:
            raise ValueError(
                "Cada classe precisa ter pelo menos cv_splits amostras. "
                f"Contagens recebidas: {class_counts.tolist()}."
            )

        parameter_grid = {
            "naive_bayes__var_smoothing": np.logspace(-12, -6, 25)
        }
        cross_validation = StratifiedKFold(
            n_splits=cv_splits,
            shuffle=True,
            random_state=self.random_state,
        )
        self.search = GridSearchCV(
            estimator=self.pipeline,
            param_grid=parameter_grid,
            scoring="roc_auc",
            cv=cross_validation,
            refit=True,
            n_jobs=n_jobs,
            return_train_score=True,
            verbose=verbose,
            error_score="raise",
        )
        self.search.fit(x_train, y_train)
        self.best_pipeline = self.search.best_estimator_
        self.is_trained = True

    def predict_probabilities(self, x: FloatArray) -> FloatArray:
        model = self._require_model()
        x = self._validate_x(x)
        classes = model.named_steps["naive_bayes"].classes_
        positive_positions = np.flatnonzero(classes == 1)
        if positive_positions.size != 1:
            raise RuntimeError("O modelo treinado não contém a classe positiva 1.")
        return np.asarray(
            model.predict_proba(x)[:, int(positive_positions[0])],
            dtype=np.float64,
        )

    def predict(
        self,
        x: FloatArray,
        threshold: float | None = None,
    ) -> IntArray:
        selected_threshold = self.decision_threshold if threshold is None else threshold
        if not 0.0 <= selected_threshold <= 1.0:
            raise ValueError("O threshold deve estar entre 0 e 1.")
        return (self.predict_probabilities(x) >= selected_threshold).astype(int)

    def optimize_threshold(
        self,
        x_validation: FloatArray,
        y_validation: IntArray,
        costs: CostConfiguration,
        *,
        minimum_recall: float = 0.90,
    ) -> pd.DataFrame:
        if not 0.0 <= minimum_recall <= 1.0:
            raise ValueError("minimum_recall deve estar entre 0 e 1.")

        x_validation, y_validation = self._validate_xy(x_validation, y_validation)
        probabilities = self.predict_probabilities(x_validation)

        # Avalia os pontos de decisão realmente possíveis, sem limitar a busca a 0,01.
        unique_probabilities = np.unique(probabilities)
        thresholds = np.unique(
            np.concatenate(([0.0], unique_probabilities, [1.0, np.nextafter(1.0, 2.0)]))
        )

        rows: list[dict[str, float | int | bool]] = []
        for threshold in thresholds:
            predictions = (probabilities >= threshold).astype(int)
            tn, fp, fn, tp = confusion_matrix(
                y_validation, predictions, labels=[0, 1]
            ).ravel()
            recall = self._safe_ratio(tp, tp + fn)
            precision = self._safe_ratio(tp, tp + fp)
            specificity = self._safe_ratio(tn, tn + fp)
            operational_cost = (
                fn * costs.false_negative_cost + fp * costs.false_positive_cost
            )
            rows.append(
                {
                    "threshold": float(min(threshold, 1.0)),
                    "cost": float(operational_cost),
                    "recall": recall,
                    "precision": precision,
                    "specificity": specificity,
                    "false_positives": int(fp),
                    "false_negatives": int(fn),
                    "meets_minimum_recall": bool(recall >= minimum_recall),
                }
            )

        results = pd.DataFrame(rows).drop_duplicates(
            subset=["threshold", "false_positives", "false_negatives"]
        )
        eligible = results[results["meets_minimum_recall"]]
        candidates = eligible if not eligible.empty else results
        best_row = candidates.sort_values(
            by=["cost", "false_negatives", "false_positives", "threshold"],
            ascending=[True, True, True, False],
        ).iloc[0]
        self.decision_threshold = float(best_row["threshold"])

        return results.sort_values(
            by=["cost", "false_negatives", "false_positives"]
        ).reset_index(drop=True)

    def evaluate(
        self,
        x_test: FloatArray,
        y_test: IntArray,
        costs: CostConfiguration,
    ) -> NaiveBayesMetrics:
        x_test, y_test = self._validate_xy(x_test, y_test)
        probabilities = self.predict_probabilities(x_test)
        predictions = self.predict(x_test)
        tn, fp, fn, tp = confusion_matrix(
            y_test, predictions, labels=[0, 1]
        ).ravel()
        clipped = np.clip(probabilities, 1e-15, 1.0 - 1e-15)

        return NaiveBayesMetrics(
            accuracy=float(accuracy_score(y_test, predictions)),
            balanced_accuracy=float(balanced_accuracy_score(y_test, predictions)),
            precision=float(precision_score(y_test, predictions, zero_division=0)),
            recall=float(recall_score(y_test, predictions, zero_division=0)),
            specificity=self._safe_ratio(tn, tn + fp),
            f1=float(f1_score(y_test, predictions, zero_division=0)),
            roc_auc=self._safe_roc_auc(y_test, probabilities),
            mcc=float(matthews_corrcoef(y_test, predictions)),
            log_loss=float(log_loss(y_test, clipped, labels=[0, 1])),
            brier_score=float(brier_score_loss(y_test, probabilities)),
            operational_cost=float(
                fn * costs.false_negative_cost + fp * costs.false_positive_cost
            ),
            true_negatives=int(tn),
            false_positives=int(fp),
            false_negatives=int(fn),
            true_positives=int(tp),
        )

    def get_best_parameters(self) -> dict[str, Any]:
        self._check_is_trained()
        assert self.search is not None
        return dict(self.search.best_params_)

    def get_best_cross_validation_score(self) -> float:
        self._check_is_trained()
        assert self.search is not None
        return float(self.search.best_score_)

    def get_class_statistics(self, feature_names: Sequence[str]) -> pd.DataFrame:
        model = self._require_model()
        self._validate_feature_names(feature_names)
        scaler: StandardScaler = model.named_steps["scaler"]
        naive_bayes: GaussianNB = model.named_steps["naive_bayes"]

        means_original = naive_bayes.theta_ * scaler.scale_ + scaler.mean_
        standard_deviations_original = np.sqrt(naive_bayes.var_) * scaler.scale_

        rows: list[dict[str, Any]] = []
        for class_index, class_value in enumerate(naive_bayes.classes_):
            for feature_index, feature_name in enumerate(feature_names):
                rows.append(
                    {
                        "class": int(class_value),
                        "class_name": self._class_name(int(class_value)),
                        "feature": feature_name,
                        "mean": float(means_original[class_index, feature_index]),
                        "standard_deviation": float(
                            standard_deviations_original[class_index, feature_index]
                        ),
                    }
                )
        return pd.DataFrame(rows)

    def get_class_priors(self) -> pd.DataFrame:
        model = self._require_model()
        naive_bayes: GaussianNB = model.named_steps["naive_bayes"]
        return pd.DataFrame(
            {
                "class": naive_bayes.classes_.astype(int),
                "class_name": [self._class_name(int(c)) for c in naive_bayes.classes_],
                "prior_probability": naive_bayes.class_prior_.astype(float),
            }
        )

    def explain_prediction(
        self,
        sample: FloatArray,
        feature_names: Sequence[str],
    ) -> pd.DataFrame:
        """Decompõe o log-score por classe em prior + evidência de cada variável."""
        model = self._require_model()
        self._validate_feature_names(feature_names)
        scaler: StandardScaler = model.named_steps["scaler"]
        naive_bayes: GaussianNB = model.named_steps["naive_bayes"]

        sample_2d = np.asarray(sample, dtype=np.float64).reshape(1, -1)
        if sample_2d.shape[1] != len(feature_names):
            raise ValueError("A amostra e feature_names possuem dimensões diferentes.")
        sample_scaled = scaler.transform(sample_2d)[0]

        rows: list[dict[str, Any]] = []
        for class_index, class_value in enumerate(naive_bayes.classes_):
            means = naive_bayes.theta_[class_index]
            variances = np.maximum(naive_bayes.var_[class_index], np.finfo(float).tiny)
            log_likelihoods = -0.5 * np.log(2.0 * np.pi * variances) - (
                (sample_scaled - means) ** 2 / (2.0 * variances)
            )
            log_prior = float(np.log(naive_bayes.class_prior_[class_index]))
            total_log_score = log_prior + float(log_likelihoods.sum())

            for feature_name, observed, contribution in zip(
                feature_names, sample_2d[0], log_likelihoods
            ):
                rows.append(
                    {
                        "class": int(class_value),
                        "class_name": self._class_name(int(class_value)),
                        "feature": feature_name,
                        "observed_value": float(observed),
                        "log_likelihood": float(contribution),
                        "log_prior": log_prior,
                        "total_log_score": total_log_score,
                    }
                )
        return pd.DataFrame(rows).sort_values(
            by=["class", "log_likelihood"], ascending=[True, False]
        ).reset_index(drop=True)

    def save(self, path: Path) -> None:
        model = self._require_model()
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "pipeline": model,
                "decision_threshold": self.decision_threshold,
                "best_parameters": self.get_best_parameters(),
                "cross_validation_roc_auc": self.get_best_cross_validation_score(),
                "random_state": self.random_state,
                "format_version": 1,
            },
            path,
        )

    @classmethod
    def load(cls, path: Path) -> "IndustrialGaussianNB":
        payload = joblib.load(path)
        required = {"pipeline", "decision_threshold"}
        missing = required.difference(payload)
        if missing:
            raise ValueError(f"Artefato inválido; campos ausentes: {sorted(missing)}")

        instance = cls(random_state=int(payload.get("random_state", 42)))
        instance.best_pipeline = payload["pipeline"]
        instance.decision_threshold = float(payload["decision_threshold"])
        instance.is_trained = True
        return instance

    def _require_model(self) -> Pipeline:
        self._check_is_trained()
        assert self.best_pipeline is not None
        return self.best_pipeline

    def _check_is_trained(self) -> None:
        if not self.is_trained or self.best_pipeline is None:
            raise RuntimeError("O Gaussian Naive Bayes ainda não foi treinado.")

    @staticmethod
    def _validate_x(x: FloatArray) -> FloatArray:
        array = np.asarray(x, dtype=np.float64)
        if array.ndim != 2:
            raise ValueError("x deve ser uma matriz bidimensional.")
        if array.shape[0] == 0 or array.shape[1] == 0:
            raise ValueError("x não pode ser vazio.")
        if not np.isfinite(array).all():
            raise ValueError("x contém NaN ou infinito.")
        return array

    @classmethod
    def _validate_xy(cls, x: FloatArray, y: IntArray) -> tuple[FloatArray, IntArray]:
        x_array = cls._validate_x(x)
        y_array = np.asarray(y, dtype=int).reshape(-1)
        if len(x_array) != len(y_array):
            raise ValueError("x e y possuem quantidades diferentes de amostras.")
        unique_classes = set(np.unique(y_array).tolist())
        if unique_classes != {0, 1}:
            raise ValueError(f"y deve conter exatamente as classes 0 e 1: {unique_classes}")
        return x_array, y_array

    @staticmethod
    def _safe_ratio(numerator: int | np.integer, denominator: int | np.integer) -> float:
        return float(numerator / denominator) if denominator else 0.0

    @staticmethod
    def _safe_roc_auc(y_true: IntArray, probabilities: FloatArray) -> float:
        return float(roc_auc_score(y_true, probabilities)) if np.unique(y_true).size == 2 else float("nan")

    @staticmethod
    def _class_name(class_value: int) -> str:
        return "falha" if class_value == 1 else "normal"

    @staticmethod
    def _validate_feature_names(feature_names: Sequence[str]) -> None:
        if not feature_names or len(set(feature_names)) != len(feature_names):
            raise ValueError("feature_names deve conter nomes únicos.")


def generate_industrial_dataset(
    number_of_samples: int = 5_000,
    random_state: int = 42,
) -> pd.DataFrame:
    if number_of_samples < 100:
        raise ValueError("Use pelo menos 100 amostras para uma avaliação significativa.")

    rng = np.random.default_rng(random_state)
    temperature = rng.normal(72.0, 12.0, number_of_samples)
    vibration = rng.normal(4.0, 1.5, number_of_samples)
    pressure = rng.normal(30.0, 5.0, number_of_samples)
    electric_current = rng.normal(15.0, 3.0, number_of_samples)
    operating_hours = rng.uniform(100.0, 12_000.0, number_of_samples)
    days_since_maintenance = rng.uniform(0.0, 365.0, number_of_samples)
    lubricant_level = rng.uniform(5.0, 100.0, number_of_samples)
    rotation_speed = rng.normal(1800.0, 250.0, number_of_samples)

    risk_score = (
        0.075 * (temperature - 70.0)
        + 0.85 * (vibration - 4.0)
        + 0.05 * (pressure - 30.0)
        + 0.12 * (electric_current - 15.0)
        + 0.00020 * (operating_hours - 5000.0)
        + 0.012 * (days_since_maintenance - 120.0)
        - 0.035 * (lubricant_level - 50.0)
        + 0.0015 * (rotation_speed - 1800.0)
    )
    risk_score += 1.25 * ((temperature > 82.0) & (vibration > 5.0))
    risk_score += 1.50 * (
        (days_since_maintenance > 220.0) & (lubricant_level < 35.0)
    )
    risk_score += 0.85 * (
        (electric_current > 18.0) & (rotation_speed > 2000.0)
    )
    risk_score += rng.normal(0.0, 0.65, number_of_samples)
    risk_score -= 3.0

    failure_probability = 1.0 / (1.0 + np.exp(-risk_score))
    machine_failure = rng.binomial(1, failure_probability, number_of_samples)

    return pd.DataFrame(
        {
            "temperature_c": temperature,
            "vibration_mm_s": vibration,
            "pressure_bar": pressure,
            "electric_current_a": electric_current,
            "operating_hours": operating_hours,
            "days_since_maintenance": days_since_maintenance,
            "lubricant_level_pct": lubricant_level,
            "rotation_speed_rpm": rotation_speed,
            "machine_failure": machine_failure,
        }
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Treina e avalia Gaussian Naive Bayes para manutenção preditiva."
    )
    parser.add_argument("--samples", type=int, default=5_000)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--minimum-recall", type=float, default=0.90)
    parser.add_argument("--false-negative-cost", type=float, default=10_000.0)
    parser.add_argument("--false-positive-cost", type=float, default=1_000.0)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--verbose-search", action="store_true")
    return parser.parse_args()


def save_reports(
    output_dir: Path,
    metrics: NaiveBayesMetrics,
    threshold_results: pd.DataFrame,
    statistics: pd.DataFrame,
    priors: pd.DataFrame,
    explanation: pd.DataFrame,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "metrics.json").write_text(
        json.dumps(asdict(metrics), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    threshold_results.to_csv(output_dir / "threshold_analysis.csv", index=False)
    statistics.to_csv(output_dir / "class_statistics.csv", index=False)
    priors.to_csv(output_dir / "class_priors.csv", index=False)
    explanation.to_csv(output_dir / "prediction_explanation.csv", index=False)


def main() -> int:
    args = parse_args()
    print(f"Python usado: {sys.executable}")

    costs = CostConfiguration(
        false_negative_cost=args.false_negative_cost,
        false_positive_cost=args.false_positive_cost,
    )
    dataset = generate_industrial_dataset(args.samples, args.random_state)
    x = dataset[FEATURE_NAMES].to_numpy(dtype=np.float64)
    y = dataset[TARGET_NAME].to_numpy(dtype=int)

    print("\nDataset industrial")
    print(f"Amostras: {len(dataset):,}")
    print(f"Variáveis: {len(FEATURE_NAMES)}")
    print(f"Normais: {(y == 0).sum():,}")
    print(f"Falhas: {(y == 1).sum():,}")
    print(f"Taxa de falha: {y.mean():.2%}")

    x_train, x_temporary, y_train, y_temporary = train_test_split(
        x,
        y,
        test_size=0.30,
        random_state=args.random_state,
        stratify=y,
    )
    x_validation, x_test, y_validation, y_test = train_test_split(
        x_temporary,
        y_temporary,
        test_size=0.50,
        random_state=args.random_state,
        stratify=y_temporary,
    )

    model = IndustrialGaussianNB(random_state=args.random_state)
    print("\nBuscando o melhor var_smoothing...")
    model.tune_and_train(
        x_train,
        y_train,
        verbose=1 if args.verbose_search else 0,
    )
    print(f"Melhores parâmetros: {model.get_best_parameters()}")
    print(
        "ROC AUC média na validação cruzada: "
        f"{model.get_best_cross_validation_score():.4f}"
    )

    threshold_results = model.optimize_threshold(
        x_validation,
        y_validation,
        costs,
        minimum_recall=args.minimum_recall,
    )
    print(f"Threshold operacional escolhido: {model.decision_threshold:.6f}")

    metrics = model.evaluate(x_test, y_test, costs)
    probabilities = model.predict_probabilities(x_test)
    predictions = model.predict(x_test)

    print("\nMatriz de confusão")
    print(
        np.array(
            [
                [metrics.true_negatives, metrics.false_positives],
                [metrics.false_negatives, metrics.true_positives],
            ]
        )
    )
    print("\nRelatório de classificação")
    print(
        classification_report(
            y_test,
            predictions,
            target_names=["normal", "falha"],
            zero_division=0,
        )
    )
    print("Métricas finais")
    for name, value in asdict(metrics).items():
        if name == "operational_cost":
            print(f"{name:22}: R$ {value:,.2f}")
        elif isinstance(value, float):
            print(f"{name:22}: {value:.4f}")
        else:
            print(f"{name:22}: {value}")

    print("\nPrimeiras previsões")
    for index in range(min(10, len(y_test))):
        print(
            f"{index + 1:02d} | real={IndustrialGaussianNB._class_name(int(y_test[index])):6} "
            f"| previsto={IndustrialGaussianNB._class_name(int(predictions[index])):6} "
            f"| risco={probabilities[index]:6.2%}"
        )

    priors = model.get_class_priors()
    statistics = model.get_class_statistics(FEATURE_NAMES)
    explanation = model.explain_prediction(x_test[0], FEATURE_NAMES)

    artifact_path = args.output_dir / "industrial_gaussian_naive_bayes.joblib"
    model.save(artifact_path)
    save_reports(
        args.output_dir,
        metrics,
        threshold_results,
        statistics,
        priors,
        explanation,
    )

    # Smoke test do artefato persistido.
    restored_model = IndustrialGaussianNB.load(artifact_path)
    if not np.allclose(
        restored_model.predict_probabilities(x_test[:10]),
        probabilities[:10],
    ):
        raise RuntimeError("O modelo recarregado não reproduziu as previsões originais.")

    print(f"\nModelo salvo em: {artifact_path}")
    print(f"Relatórios salvos em: {args.output_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
