from __future__ import annotations

import sys
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


@dataclass
class IndustrialMetrics:
    accuracy: float
    precision: float
    recall: float
    f1: float
    roc_auc: float
    operational_cost: float


class IndustrialFailureModel:
    def __init__(
        self,
        max_iter: int = 2000,
        random_state: int = 42,
        decision_threshold: float = 0.50,
    ) -> None:
        self.scaler = StandardScaler()

        self.model = LogisticRegression(
            max_iter=max_iter,
            random_state=random_state,
            class_weight="balanced",
        )

        self.decision_threshold = decision_threshold
        self.is_trained = False

    def train(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
    ) -> None:
        x_train_scaled = self.scaler.fit_transform(x_train)

        self.model.fit(x_train_scaled, y_train)
        self.is_trained = True

    def predict_probabilities(
        self,
        x: np.ndarray,
    ) -> np.ndarray:
        if not self.is_trained:
            raise RuntimeError(
                "O modelo precisa ser treinado antes da previsão."
            )

        x_scaled = self.scaler.transform(x)

        return self.model.predict_proba(x_scaled)[:, 1]

    def predict(
        self,
        x: np.ndarray,
    ) -> np.ndarray:
        failure_probabilities = self.predict_probabilities(x)

        return (
            failure_probabilities >= self.decision_threshold
        ).astype(int)

    def evaluate(
        self,
        x_test: np.ndarray,
        y_test: np.ndarray,
        false_negative_cost: float = 10000.0,
        false_positive_cost: float = 1000.0,
    ) -> IndustrialMetrics:
        predictions = self.predict(x_test)
        probabilities = self.predict_probabilities(x_test)

        tn, fp, fn, tp = confusion_matrix(
            y_test,
            predictions,
        ).ravel()

        operational_cost = (
            fn * false_negative_cost
            + fp * false_positive_cost
        )

        return IndustrialMetrics(
            accuracy=accuracy_score(y_test, predictions),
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
            f1=f1_score(
                y_test,
                predictions,
                zero_division=0,
            ),
            roc_auc=roc_auc_score(
                y_test,
                probabilities,
            ),
            operational_cost=operational_cost,
        )

    def get_parameters(
        self,
        feature_names: list[str],
    ) -> dict[str, float]:
        if not self.is_trained:
            raise RuntimeError(
                "O modelo precisa ser treinado antes "
                "de acessar os parâmetros."
            )

        weights = self.model.coef_[0]

        parameters = {
            feature_name: float(weight)
            for feature_name, weight in zip(
                feature_names,
                weights,
            )
        }

        parameters["bias"] = float(
            self.model.intercept_[0]
        )

        return parameters


def generate_industrial_dataset(
    number_of_samples: int = 3000,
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
        low=100.0,
        high=12000.0,
        size=number_of_samples,
    )

    maintenance_days = rng.uniform(
        low=0.0,
        high=365.0,
        size=number_of_samples,
    )

    lubricant_level = rng.uniform(
        low=5.0,
        high=100.0,
        size=number_of_samples,
    )

    rotation_speed = rng.normal(
        loc=1800.0,
        scale=250.0,
        size=number_of_samples,
    )

    # Função de risco construída para gerar falhas.
    risk_score = (
        0.075 * (temperature - 70.0)
        + 0.85 * (vibration - 4.0)
        + 0.05 * (pressure - 30.0)
        + 0.12 * (electric_current - 15.0)
        + 0.00020 * (operating_hours - 5000.0)
        + 0.012 * (maintenance_days - 120.0)
        - 0.035 * (lubricant_level - 50.0)
        + 0.0015 * (rotation_speed - 1800.0)
        - 2.8
    )

    failure_probability = 1.0 / (
        1.0 + np.exp(-risk_score)
    )

    machine_failure = rng.binomial(
        n=1,
        p=failure_probability,
        size=number_of_samples,
    )

    return pd.DataFrame(
        {
            "temperature_c": temperature,
            "vibration_mm_s": vibration,
            "pressure_bar": pressure,
            "electric_current_a": electric_current,
            "operating_hours": operating_hours,
            "days_since_maintenance": maintenance_days,
            "lubricant_level_pct": lubricant_level,
            "rotation_speed_rpm": rotation_speed,
            "machine_failure": machine_failure,
        }
    )


def main() -> None:
    print(f"Python usado: {sys.executable}")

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
    print(f"Amostras: {x.shape[0]}")
    print(f"Variáveis: {x.shape[1]}")
    print(f"Máquinas normais: {(y == 0).sum()}")
    print(f"Falhas: {(y == 1).sum()}")
    print(f"Taxa de falha: {y.mean():.2%}")

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    model = IndustrialFailureModel(
        decision_threshold=0.40,
    )

    print("\nTreinando modelo industrial...")
    model.train(x_train, y_train)

    predictions = model.predict(x_test)
    probabilities = model.predict_probabilities(x_test)

    metrics = model.evaluate(
        x_test,
        y_test,
        false_negative_cost=10000.0,
        false_positive_cost=1000.0,
    )

    parameters = model.get_parameters(feature_names)

    print("\nPrimeiras previsões:")

    for index in range(15):
        real = int(y_test[index])
        predicted = int(predictions[index])
        probability = probabilities[index]

        real_label = (
            "falha"
            if real == 1
            else "normal"
        )

        predicted_label = (
            "falha"
            if predicted == 1
            else "normal"
        )

        print(
            f"{index + 1:02d} | "
            f"real={real_label:6} | "
            f"previsto={predicted_label:6} | "
            f"risco={probability:.2%}"
        )

    confusion = confusion_matrix(
        y_test,
        predictions,
    )

    tn, fp, fn, tp = confusion.ravel()

    print("\nMatriz de confusão:")
    print(confusion)

    print("\nInterpretação operacional:")
    print(f"Máquinas normais identificadas: {tn}")
    print(f"Falsos alarmes: {fp}")
    print(f"Falhas não detectadas: {fn}")
    print(f"Falhas detectadas: {tp}")

    print("\nRelatório de classificação:")
    print(
        classification_report(
            y_test,
            predictions,
            target_names=[
                "normal",
                "falha",
            ],
            zero_division=0,
        )
    )

    print("Métricas:")
    print(f"Accuracy:        {metrics.accuracy:.4f}")
    print(f"Precision:       {metrics.precision:.4f}")
    print(f"Recall:          {metrics.recall:.4f}")
    print(f"F1-score:        {metrics.f1:.4f}")
    print(f"ROC AUC:         {metrics.roc_auc:.4f}")
    print(
        f"Custo operacional: "
        f"R$ {metrics.operational_cost:,.2f}"
    )

    sorted_parameters = sorted(
        (
            (feature, weight)
            for feature, weight in parameters.items()
            if feature != "bias"
        ),
        key=lambda item: abs(item[1]),
        reverse=True,
    )

    print("\nPesos aprendidos:")

    for feature, weight in sorted_parameters:
        direction = (
            "aumenta risco"
            if weight > 0
            else "reduz risco"
        )

        print(
            f"{feature:>24}: "
            f"{weight:>9.4f} | "
            f"{direction}"
        )

    print(f"\nBias: {parameters['bias']:.4f}")


if __name__ == "__main__":
    main()