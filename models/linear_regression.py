from __future__ import annotations

import sys
from dataclasses import dataclass

import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


@dataclass
class RegressionMetrics:
    mae: float
    mse: float
    rmse: float
    r2: float


class LinearRegressionModel:
    def __init__(self) -> None:
        self.model = LinearRegression()
        self.scaler = StandardScaler()
        self.is_trained = False

    def train(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
    ) -> None:
        """
        Padroniza os dados e treina a regressão linear.
        """

        x_train_scaled = self.scaler.fit_transform(x_train)

        self.model.fit(x_train_scaled, y_train)
        self.is_trained = True

    def predict(self, x: np.ndarray) -> np.ndarray:
        """
        Gera previsões usando os mesmos parâmetros de
        padronização aprendidos no treinamento.
        """

        if not self.is_trained:
            raise RuntimeError(
                "O modelo precisa ser treinado antes da previsão."
            )

        x_scaled = self.scaler.transform(x)

        return self.model.predict(x_scaled)

    def evaluate(
        self,
        x_test: np.ndarray,
        y_test: np.ndarray,
    ) -> RegressionMetrics:
        predictions = self.predict(x_test)

        mse = mean_squared_error(y_test, predictions)

        return RegressionMetrics(
            mae=mean_absolute_error(y_test, predictions),
            mse=mse,
            rmse=float(np.sqrt(mse)),
            r2=r2_score(y_test, predictions),
        )

    def get_parameters(
        self,
        feature_names: list[str],
    ) -> dict[str, float]:
        """
        Retorna o peso aprendido para cada variável.
        """

        if not self.is_trained:
            raise RuntimeError(
                "O modelo precisa ser treinado antes "
                "de acessar os parâmetros."
            )

        parameters = {
            feature_name: float(weight)
            for feature_name, weight in zip(
                feature_names,
                self.model.coef_,
            )
        }

        parameters["bias"] = float(self.model.intercept_)

        return parameters


def load_dataset() -> tuple[
    np.ndarray,
    np.ndarray,
    list[str],
]:
    dataset = load_diabetes()

    x = dataset.data
    y = dataset.target
    feature_names = list(dataset.feature_names)

    return x, y, feature_names


def main() -> None:
    print(f"Python usado: {sys.executable}")

    x, y, feature_names = load_dataset()

    print("\nDataset carregado:")
    print(f"Amostras: {x.shape[0]}")
    print(f"Variáveis: {x.shape[1]}")
    print(f"Formato de X: {x.shape}")
    print(f"Formato de y: {y.shape}")

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.20,
        random_state=42,
    )

    print("\nDivisão dos dados:")
    print(f"Treinamento: {x_train.shape[0]} amostras")
    print(f"Teste: {x_test.shape[0]} amostras")

    model = LinearRegressionModel()

    print("\nTreinando regressão linear...")
    model.train(x_train, y_train)

    parameters = model.get_parameters(feature_names)
    metrics = model.evaluate(x_test, y_test)

    print("\nParâmetros aprendidos:")

    for feature_name in feature_names:
        weight = parameters[feature_name]
        print(f"{feature_name:>4}: {weight:>10.4f}")

    print(f"bias: {parameters['bias']:>10.4f}")

    predictions = model.predict(x_test)

    print("\nPrimeiras previsões do conjunto de teste:")

    for index, (real, predicted) in enumerate(
        zip(y_test[:10], predictions[:10]),
        start=1,
    ):
        error = real - predicted

        print(
            f"{index:02d} | "
            f"real={real:7.2f} | "
            f"previsto={predicted:7.2f} | "
            f"erro={error:7.2f}"
        )

    print("\nMétricas no conjunto de teste:")
    print(f"MAE:  {metrics.mae:.4f}")
    print(f"MSE:  {metrics.mse:.4f}")
    print(f"RMSE: {metrics.rmse:.4f}")
    print(f"R²:   {metrics.r2:.4f}")


if __name__ == "__main__":
    main()