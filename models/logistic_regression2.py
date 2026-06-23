from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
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
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


@dataclass(frozen=True)
class CostConfiguration:
    false_negative_cost: float = 10_000.0
    false_positive_cost: float = 1_000.0


@dataclass(frozen=True)
class IndustrialMetrics:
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


class IndustrialFailureModel:
    def __init__(
        self,
        random_state: int = 42,
        regularization_strength: float = 1.0,
    ) -> None:
        self.pipeline = Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    LogisticRegression(
                        C=regularization_strength,
                        max_iter=3000,
                        class_weight="balanced",
                        random_state=random_state,
                    ),
                ),
            ]
        )

        self.decision_threshold = 0.50
        self.is_trained = False

    def train(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
    ) -> None:
        self.pipeline.fit(x_train, y_train)
        self.is_trained = True

    def predict_probabilities(
        self,
        x: np.ndarray,
    ) -> np.ndarray:
        self._check_is_trained()

        return self.pipeline.predict_proba(x)[:, 1]

    def predict(
        self,
        x: np.ndarray,
        threshold: float | None = None,
    ) -> np.ndarray:
        selected_threshold = (
            self.decision_threshold
            if threshold is None
            else threshold
        )

        probabilities = self.predict_probabilities(x)

        return (probabilities >= selected_threshold).astype(int)

    def optimize_threshold(
        self,
        x_validation: np.ndarray,
        y_validation: np.ndarray,
        costs: CostConfiguration,
        minimum_recall: float = 0.90,
    ) -> pd.DataFrame:
        """
        Escolhe o limiar que minimiza o custo operacional na validação.

        O conjunto de teste não participa dessa escolha.
        """

        probabilities = self.predict_probabilities(x_validation)
        results: list[dict[str, float | int]] = []

        for threshold in np.arange(0.05, 0.951, 0.01):
            predictions = (
                probabilities >= threshold
            ).astype(int)

            tn, fp, fn, tp = confusion_matrix(
                y_validation,
                predictions,
                labels=[0, 1],
            ).ravel()

            recall = (
                tp / (tp + fn)
                if (tp + fn) > 0
                else 0.0
            )

            precision = (
                tp / (tp + fp)
                if (tp + fp) > 0
                else 0.0
            )

            operational_cost = (
                fn * costs.false_negative_cost
                + fp * costs.false_positive_cost
            )

            results.append(
                {
                    "threshold": float(threshold),
                    "cost": float(operational_cost),
                    "recall": float(recall),
                    "precision": float(precision),
                    "false_positives": int(fp),
                    "false_negatives": int(fn),
                }
            )

        threshold_results = pd.DataFrame(results)

        eligible_results = threshold_results[
            threshold_results["recall"] >= minimum_recall
        ]

        if eligible_results.empty:
            eligible_results = threshold_results

        best_row = eligible_results.sort_values(
            by=[
                "cost",
                "false_negatives",
                "false_positives",
            ]
        ).iloc[0]

        self.decision_threshold = float(
            best_row["threshold"]
        )

        return threshold_results.sort_values(
            by="cost"
        ).reset_index(drop=True)

    def evaluate(
        self,
        x_test: np.ndarray,
        y_test: np.ndarray,
        costs: CostConfiguration,
    ) -> IndustrialMetrics:
        probabilities = self.predict_probabilities(x_test)
        predictions = self.predict(x_test)

        tn, fp, fn, tp = confusion_matrix(
            y_test,
            predictions,
            labels=[0, 1],
        ).ravel()

        specificity = (
            tn / (tn + fp)
            if (tn + fp) > 0
            else 0.0
        )

        operational_cost = (
            fn * costs.false_negative_cost
            + fp * costs.false_positive_cost
        )

        clipped_probabilities = np.clip(
            probabilities,
            1e-15,
            1.0 - 1e-15,
        )

        return IndustrialMetrics(
            accuracy=accuracy_score(
                y_test,
                predictions,
            ),
            balanced_accuracy=balanced_accuracy_score(
                y_test,
                predictions,
            ),
            precision=precision_score(
                y_test,
                predictions,
                zero_division=0,
            ),
            recall=recall_score(
                y_test,
                predictions,
                zero_division=0,
            ),
            specificity=float(specificity),
            f1=f1_score(
                y_test,
                predictions,
                zero_division=0,
            ),
            roc_auc=roc_auc_score(
                y_test,
                probabilities,
            ),
            mcc=matthews_corrcoef(
                y_test,
                predictions,
            ),
            log_loss=log_loss(
                y_test,
                clipped_probabilities,
            ),
            brier_score=brier_score_loss(
                y_test,
                probabilities,
            ),
            operational_cost=float(operational_cost),
            true_negatives=int(tn),
            false_positives=int(fp),
            false_negatives=int(fn),
            true_positives=int(tp),
        )

    def get_feature_parameters(
        self,
        feature_names: list[str],
    ) -> pd.DataFrame:
        self._check_is_trained()

        classifier = self.pipeline.named_steps["classifier"]
        coefficients = classifier.coef_[0]

        parameter_table = pd.DataFrame(
            {
                "feature": feature_names,
                "coefficient": coefficients,
                "odds_ratio": np.exp(coefficients),
            }
        )

        parameter_table["absolute_coefficient"] = (
            parameter_table["coefficient"].abs()
        )

        parameter_table["direction"] = np.where(
            parameter_table["coefficient"] > 0,
            "aumenta risco",
            "reduz risco",
        )

        return parameter_table.sort_values(
            by="absolute_coefficient",
            ascending=False,
        ).reset_index(drop=True)

    def get_bias(self) -> float:
        self._check_is_trained()

        classifier = self.pipeline.named_steps["classifier"]

        return float(classifier.intercept_[0])

    def save(self, path: Path) -> None:
        self._check_is_trained()

        path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        joblib.dump(
            {
                "pipeline": self.pipeline,
                "decision_threshold": self.decision_threshold,
            },
            path,
        )

    def _check_is_trained(self) -> None:
        if not self.is_trained:
            raise RuntimeError(
                "O modelo precisa ser treinado primeiro."
            )


def generate_industrial_dataset(
    number_of_samples: int = 5000,
    random_state: int = 42,
) -> pd.DataFrame:
    rng = np.random.default_rng(random_state)

    temperature = rng.normal(
        loc=72.0,
        scale=12.0,
        size=number_of_samples,
    )

    vibration = rng.normal(
        loc=4.0,
        scale=1.5,
        size=number_of_samples,
    )

    pressure = rng.normal(
        loc=30.0,
        scale=5.0,
        size=number_of_samples,
    )

    electric_current = rng.normal(
        loc=15.0,
        scale=3.0,
        size=number_of_samples,
    )

    operating_hours = rng.uniform(
        100.0,
        12_000.0,
        number_of_samples,
    )

    days_since_maintenance = rng.uniform(
        0.0,
        365.0,
        number_of_samples,
    )

    lubricant_level = rng.uniform(
        5.0,
        100.0,
        number_of_samples,
    )

    rotation_speed = rng.normal(
        loc=1800.0,
        scale=250.0,
        size=number_of_samples,
    )

    # Relações lineares principais.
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

    # Interações industriais mais realistas.
    high_temperature_vibration = (
        (temperature > 82.0)
        & (vibration > 5.0)
    )

    poor_maintenance_lubrication = (
        (days_since_maintenance > 220.0)
        & (lubricant_level < 35.0)
    )

    overloaded_machine = (
        (electric_current > 18.0)
        & (rotation_speed > 2000.0)
    )

    risk_score += (
        1.25 * high_temperature_vibration
        + 1.50 * poor_maintenance_lubrication
        + 0.85 * overloaded_machine
    )

    # Ruído representa sensores imperfeitos e fatores não observados.
    risk_score += rng.normal(
        loc=0.0,
        scale=0.65,
        size=number_of_samples,
    )

    risk_score -= 3.0

    failure_probability = 1.0 / (
        1.0 + np.exp(-risk_score)
    )

    machine_failure = rng.binomial(
        n=1,
        p=failure_probability,
    )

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


def main() -> None:
    print(f"Python usado: {sys.executable}")

    costs = CostConfiguration(
        false_negative_cost=10_000.0,
        false_positive_cost=1_000.0,
    )

    dataset = generate_industrial_dataset()

    feature_names = [
        "temperature_c",
        "vibration_mm_s",
        "pressure_bar",
        "electric_current_a",
        "operating_hours",
        "days_since_maintenance",
        "lubricant_level_pct",
        "rotation_speed_rpm",
    ]

    x = dataset[feature_names].to_numpy()
    y = dataset["machine_failure"].to_numpy()

    print("\nDataset industrial:")
    print(f"Amostras: {len(dataset)}")
    print(f"Variáveis: {len(feature_names)}")
    print(f"Normais: {(y == 0).sum()}")
    print(f"Falhas: {(y == 1).sum()}")
    print(f"Taxa de falha: {y.mean():.2%}")

    # 70% treino, 15% validação e 15% teste.
    x_train, x_temporary, y_train, y_temporary = (
        train_test_split(
            x,
            y,
            test_size=0.30,
            random_state=42,
            stratify=y,
        )
    )

    x_validation, x_test, y_validation, y_test = (
        train_test_split(
            x_temporary,
            y_temporary,
            test_size=0.50,
            random_state=42,
            stratify=y_temporary,
        )
    )

    print("\nDivisão dos dados:")
    print(f"Treinamento: {len(x_train)}")
    print(f"Validação:   {len(x_validation)}")
    print(f"Teste:       {len(x_test)}")

    model = IndustrialFailureModel(
        random_state=42,
        regularization_strength=1.0,
    )

    print("\nTreinando modelo...")
    model.train(x_train, y_train)

    print("\nOtimizando limiar na validação...")

    threshold_results = model.optimize_threshold(
        x_validation=x_validation,
        y_validation=y_validation,
        costs=costs,
        minimum_recall=0.90,
    )

    print(
        f"Limiar escolhido: "
        f"{model.decision_threshold:.2f}"
    )

    print("\nCinco melhores limiares por custo:")
    print(
        threshold_results[
            [
                "threshold",
                "cost",
                "recall",
                "precision",
                "false_positives",
                "false_negatives",
            ]
        ]
        .head(5)
        .to_string(index=False)
    )

    metrics = model.evaluate(
        x_test=x_test,
        y_test=y_test,
        costs=costs,
    )

    probabilities = model.predict_probabilities(x_test)
    predictions = model.predict(x_test)

    print("\nPrimeiras previsões no teste:")

    for index in range(min(15, len(y_test))):
        real_label = (
            "falha"
            if y_test[index] == 1
            else "normal"
        )

        predicted_label = (
            "falha"
            if predictions[index] == 1
            else "normal"
        )

        print(
            f"{index + 1:02d} | "
            f"real={real_label:6} | "
            f"previsto={predicted_label:6} | "
            f"risco={probabilities[index]:6.2%}"
        )

    print("\nMatriz de confusão:")
    print(
        np.array(
            [
                [
                    metrics.true_negatives,
                    metrics.false_positives,
                ],
                [
                    metrics.false_negatives,
                    metrics.true_positives,
                ],
            ]
        )
    )

    print("\nInterpretação operacional:")
    print(
        f"Máquinas normais liberadas: "
        f"{metrics.true_negatives}"
    )
    print(
        f"Falsos alarmes: "
        f"{metrics.false_positives}"
    )
    print(
        f"Falhas não detectadas: "
        f"{metrics.false_negatives}"
    )
    print(
        f"Falhas detectadas: "
        f"{metrics.true_positives}"
    )

    print("\nRelatório de classificação:")
    print(
        classification_report(
            y_test,
            predictions,
            target_names=["normal", "falha"],
            zero_division=0,
        )
    )

    print("Métricas finais no teste:")
    print(
        f"Accuracy:           "
        f"{metrics.accuracy:.4f}"
    )
    print(
        f"Balanced Accuracy:  "
        f"{metrics.balanced_accuracy:.4f}"
    )
    print(
        f"Precision:          "
        f"{metrics.precision:.4f}"
    )
    print(
        f"Recall:             "
        f"{metrics.recall:.4f}"
    )
    print(
        f"Specificity:        "
        f"{metrics.specificity:.4f}"
    )
    print(
        f"F1-score:           "
        f"{metrics.f1:.4f}"
    )
    print(
        f"ROC AUC:            "
        f"{metrics.roc_auc:.4f}"
    )
    print(
        f"MCC:                "
        f"{metrics.mcc:.4f}"
    )
    print(
        f"Log Loss:           "
        f"{metrics.log_loss:.4f}"
    )
    print(
        f"Brier Score:        "
        f"{metrics.brier_score:.4f}"
    )
    print(
        f"Custo operacional:  "
        f"R$ {metrics.operational_cost:,.2f}"
    )

    parameters = model.get_feature_parameters(
        feature_names
    )

    print("\nParâmetros aprendidos:")
    print(
        parameters[
            [
                "feature",
                "coefficient",
                "odds_ratio",
                "direction",
            ]
        ].to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        )
    )

    print(f"\nBias: {model.get_bias():.4f}")

    model_path = Path(
        "artifacts/industrial_failure_model.joblib"
    )

    model.save(model_path)

    print(f"\nModelo salvo em: {model_path}")


if __name__ == "__main__":
    main()