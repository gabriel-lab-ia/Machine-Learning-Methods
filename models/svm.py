from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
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
from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedKFold,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


@dataclass(frozen=True)
class CostConfiguration:
    false_negative_cost: float = 10_000.0
    false_positive_cost: float = 1_000.0


@dataclass(frozen=True)
class SVMMetrics:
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


class AdvancedIndustrialSVM:
    def __init__(
        self,
        random_state: int = 42,
    ) -> None:
        self.random_state = random_state

        self.base_pipeline = Pipeline(
            steps=[
                (
                    "scaler",
                    StandardScaler(),
                ),
                (
                    "svm",
                    SVC(
                        probability=True,
                        random_state=random_state,
                        cache_size=1500,
                    ),
                ),
            ]
        )

        self.search: RandomizedSearchCV | None = None
        self.best_pipeline: Pipeline | None = None

        self.decision_threshold = 0.50
        self.is_trained = False

    def tune_and_train(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        number_of_iterations: int = 36,
    ) -> None:
        """
        Compara diferentes geometrias de fronteira:

        - linear
        - RBF
        - polinomial

        A seleção usa ROC AUC em validação cruzada.
        """

        parameter_distributions: list[dict[str, Any]] = [
            {
                "svm__kernel": ["linear"],
                "svm__C": np.logspace(
                    -2,
                    2,
                    20,
                ),
                "svm__class_weight": [
                    None,
                    "balanced",
                ],
            },
            {
                "svm__kernel": ["rbf"],
                "svm__C": np.logspace(
                    -2,
                    3,
                    25,
                ),
                "svm__gamma": np.logspace(
                    -4,
                    1,
                    25,
                ),
                "svm__class_weight": [
                    None,
                    "balanced",
                ],
            },
            {
                "svm__kernel": ["poly"],
                "svm__C": np.logspace(
                    -2,
                    2,
                    20,
                ),
                "svm__gamma": np.logspace(
                    -4,
                    0,
                    20,
                ),
                "svm__degree": [
                    2,
                    3,
                    4,
                ],
                "svm__coef0": [
                    0.0,
                    0.5,
                    1.0,
                ],
                "svm__class_weight": [
                    None,
                    "balanced",
                ],
            },
        ]

        cross_validation = StratifiedKFold(
            n_splits=5,
            shuffle=True,
            random_state=self.random_state,
        )

        self.search = RandomizedSearchCV(
            estimator=self.base_pipeline,
            param_distributions=parameter_distributions,
            n_iter=number_of_iterations,
            scoring="roc_auc",
            cv=cross_validation,
            refit=True,
            n_jobs=-1,
            random_state=self.random_state,
            verbose=1,
            return_train_score=True,
        )

        self.search.fit(
            x_train,
            y_train,
        )

        self.best_pipeline = self.search.best_estimator_
        self.is_trained = True

    def predict_probabilities(
        self,
        x: np.ndarray,
    ) -> np.ndarray:
        self._check_is_trained()

        assert self.best_pipeline is not None

        return self.best_pipeline.predict_proba(x)[:, 1]

    def decision_scores(
        self,
        x: np.ndarray,
    ) -> np.ndarray:
        """
        Retorna a posição de cada amostra em relação
        à fronteira de decisão.

        Valores próximos de zero ficam perto da margem.
        """

        self._check_is_trained()

        assert self.best_pipeline is not None

        return self.best_pipeline.decision_function(x)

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

        return (
            probabilities >= selected_threshold
        ).astype(int)

    def optimize_threshold(
        self,
        x_validation: np.ndarray,
        y_validation: np.ndarray,
        costs: CostConfiguration,
        minimum_recall: float = 0.90,
    ) -> pd.DataFrame:
        """
        Escolhe o threshold de menor custo operacional
        usando somente o conjunto de validação.
        """

        probabilities = self.predict_probabilities(
            x_validation
        )

        rows: list[dict[str, float | int]] = []

        for threshold in np.arange(
            0.01,
            0.991,
            0.01,
        ):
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

            specificity = (
                tn / (tn + fp)
                if (tn + fp) > 0
                else 0.0
            )

            operational_cost = (
                fn * costs.false_negative_cost
                + fp * costs.false_positive_cost
            )

            rows.append(
                {
                    "threshold": float(threshold),
                    "cost": float(operational_cost),
                    "recall": float(recall),
                    "precision": float(precision),
                    "specificity": float(specificity),
                    "false_positives": int(fp),
                    "false_negatives": int(fn),
                }
            )

        results = pd.DataFrame(rows)

        eligible_results = results[
            results["recall"] >= minimum_recall
        ]

        if eligible_results.empty:
            eligible_results = results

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

        return results.sort_values(
            by="cost"
        ).reset_index(drop=True)

    def evaluate(
        self,
        x_test: np.ndarray,
        y_test: np.ndarray,
        costs: CostConfiguration,
    ) -> SVMMetrics:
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

        return SVMMetrics(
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
            operational_cost=float(
                operational_cost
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

    def get_support_vector_summary(
        self,
    ) -> pd.DataFrame:
        """
        Retorna quantos vetores de suporte foram usados
        em cada classe.

        Vetores de suporte são as amostras que sustentam
        geometricamente a fronteira.
        """

        self._check_is_trained()

        assert self.best_pipeline is not None

        svm = self.best_pipeline.named_steps["svm"]

        rows = []

        for class_value, number_of_vectors in zip(
            svm.classes_,
            svm.n_support_,
        ):
            rows.append(
                {
                    "class": int(class_value),
                    "class_name": (
                        "falha"
                        if int(class_value) == 1
                        else "normal"
                    ),
                    "support_vectors": int(
                        number_of_vectors
                    ),
                }
            )

        return pd.DataFrame(rows)

    def get_linear_feature_weights(
        self,
        feature_names: list[str],
    ) -> pd.DataFrame | None:
        """
        Retorna pesos somente quando o kernel escolhido
        for linear.

        Kernels RBF e polinomial não possuem um único
        vetor de pesos interpretável no espaço original.
        """

        self._check_is_trained()

        assert self.best_pipeline is not None

        svm = self.best_pipeline.named_steps["svm"]

        if svm.kernel != "linear":
            return None

        coefficients = svm.coef_[0]

        table = pd.DataFrame(
            {
                "feature": feature_names,
                "coefficient": coefficients,
                "absolute_coefficient": np.abs(
                    coefficients
                ),
                "direction": np.where(
                    coefficients > 0,
                    "aumenta decisão de falha",
                    "reduz decisão de falha",
                ),
            }
        )

        return table.sort_values(
            by="absolute_coefficient",
            ascending=False,
        ).reset_index(drop=True)

    def explain_margin(
        self,
        x: np.ndarray,
        y_true: np.ndarray | None = None,
    ) -> pd.DataFrame:
        """
        Mostra probabilidade, decisão e distância assinada
        em relação à fronteira.

        Quanto menor |decision_score|, mais ambígua
        é a observação.
        """

        probabilities = self.predict_probabilities(x)
        predictions = self.predict(x)
        scores = self.decision_scores(x)

        explanation = pd.DataFrame(
            {
                "probability_failure": probabilities,
                "prediction": predictions,
                "decision_score": scores,
                "absolute_margin": np.abs(scores),
            }
        )

        explanation["predicted_label"] = np.where(
            explanation["prediction"] == 1,
            "falha",
            "normal",
        )

        if y_true is not None:
            explanation["true_class"] = y_true
            explanation["true_label"] = np.where(
                y_true == 1,
                "falha",
                "normal",
            )

            explanation["correct"] = (
                explanation["prediction"]
                == explanation["true_class"]
            )

        return explanation.sort_values(
            by="absolute_margin",
            ascending=True,
        ).reset_index(drop=True)

    def save(
        self,
        path: Path,
    ) -> None:
        self._check_is_trained()

        path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        joblib.dump(
            {
                "pipeline": self.best_pipeline,
                "decision_threshold": (
                    self.decision_threshold
                ),
                "best_parameters": (
                    self.get_best_parameters()
                ),
                "cross_validation_roc_auc": (
                    self.get_best_cross_validation_score()
                ),
            },
            path,
        )

    def _check_is_trained(self) -> None:
        if not self.is_trained:
            raise RuntimeError(
                "O modelo SVM ainda não foi treinado."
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
        low=100.0,
        high=12_000.0,
        size=number_of_samples,
    )

    days_since_maintenance = rng.uniform(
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

    risk_score = (
        0.075 * (temperature - 70.0)
        + 0.85 * (vibration - 4.0)
        + 0.05 * (pressure - 30.0)
        + 0.12 * (electric_current - 15.0)
        + 0.00020 * (
            operating_hours - 5000.0
        )
        + 0.012 * (
            days_since_maintenance - 120.0
        )
        - 0.035 * (
            lubricant_level - 50.0
        )
        + 0.0015 * (
            rotation_speed - 1800.0
        )
    )

    high_temperature_vibration = (
        (temperature > 82.0)
        & (vibration > 5.0)
    )

    poor_maintenance_lubrication = (
        (days_since_maintenance > 220.0)
        & (lubricant_level < 35.0)
    )

    electrical_overload = (
        (electric_current > 18.0)
        & (rotation_speed > 2000.0)
    )

    risk_score += (
        1.25 * high_temperature_vibration
        + 1.50 * poor_maintenance_lubrication
        + 0.85 * electrical_overload
    )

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
        size=number_of_samples,
    )

    return pd.DataFrame(
        {
            "temperature_c": temperature,
            "vibration_mm_s": vibration,
            "pressure_bar": pressure,
            "electric_current_a": electric_current,
            "operating_hours": operating_hours,
            "days_since_maintenance": (
                days_since_maintenance
            ),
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

    dataset = generate_industrial_dataset(
        number_of_samples=5000,
        random_state=42,
    )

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

    model = AdvancedIndustrialSVM(
        random_state=42,
    )

    print(
        "\nBuscando kernel e hiperparâmetros do SVM..."
    )

    model.tune_and_train(
        x_train=x_train,
        y_train=y_train,
        number_of_iterations=36,
    )

    print("\nMelhores hiperparâmetros:")

    for parameter, value in (
        model.get_best_parameters().items()
    ):
        print(f"{parameter}: {value}")

    print(
        "\nROC AUC média na validação cruzada: "
        f"{model.get_best_cross_validation_score():.4f}"
    )

    print("\nOtimizando threshold por custo...")

    threshold_results = model.optimize_threshold(
        x_validation=x_validation,
        y_validation=y_validation,
        costs=costs,
        minimum_recall=0.90,
    )

    print(
        f"Threshold escolhido: "
        f"{model.decision_threshold:.2f}"
    )

    print("\nCinco melhores thresholds:")

    print(
        threshold_results[
            [
                "threshold",
                "cost",
                "recall",
                "precision",
                "specificity",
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

    probabilities = model.predict_probabilities(
        x_test
    )

    predictions = model.predict(x_test)
    decision_scores = model.decision_scores(x_test)

    print("\nPrimeiras previsões:")

    for index in range(15):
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
            f"risco={probabilities[index]:6.2%} | "
            f"score={decision_scores[index]:8.4f}"
        )

    confusion = np.array(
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

    print("\nMatriz de confusão:")
    print(confusion)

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

    print("Métricas finais:")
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

    print("\nVetores de suporte:")

    support_summary = (
        model.get_support_vector_summary()
    )

    print(
        support_summary.to_string(
            index=False
        )
    )

    total_support_vectors = int(
        support_summary[
            "support_vectors"
        ].sum()
    )

    print(
        f"\nTotal de vetores de suporte: "
        f"{total_support_vectors}"
    )

    print(
        "Percentual do treino usado como suporte: "
        f"{total_support_vectors / len(x_train):.2%}"
    )

    linear_weights = (
        model.get_linear_feature_weights(
            feature_names
        )
    )

    if linear_weights is not None:
        print("\nPesos do kernel linear:")

        print(
            linear_weights[
                [
                    "feature",
                    "coefficient",
                    "direction",
                ]
            ].to_string(
                index=False,
                float_format=lambda value: (
                    f"{value:.4f}"
                ),
            )
        )
    else:
        print(
            "\nO kernel selecionado é não linear; "
            "não existe um único vetor de pesos "
            "interpretável no espaço original."
        )

    print("\nAmostras mais próximas da margem:")

    margin_explanation = model.explain_margin(
        x=x_test,
        y_true=y_test,
    )

    print(
        margin_explanation[
            [
                "true_label",
                "predicted_label",
                "probability_failure",
                "decision_score",
                "absolute_margin",
                "correct",
            ]
        ]
        .head(15)
        .to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        )
    )

    artifact_path = Path(
        "artifacts/industrial_svm_model.joblib"
    )

    model.save(artifact_path)

    print(f"\nModelo salvo em: {artifact_path}")


if __name__ == "__main__":
    main()