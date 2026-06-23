from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    confusion_matrix,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


@dataclass(frozen=True)
class ClusteringMetrics:
    number_of_clusters: int
    inertia: float
    silhouette: float
    calinski_harabasz: float
    davies_bouldin: float
    adjusted_rand_index: float | None = None


@dataclass(frozen=True)
class TurbinePrediction:
    cluster: int
    regime_name: str
    distance_to_centroid: float
    anomaly_score: float
    is_anomaly: bool


class TurbineRegimeKMeans:
    def __init__(
        self,
        random_state: int = 42,
    ) -> None:
        self.random_state = random_state

        self.scaler = StandardScaler()
        self.model: KMeans | None = None

        self.best_number_of_clusters: int | None = None
        self.metrics: ClusteringMetrics | None = None

        self.anomaly_threshold: float | None = None
        self.cluster_regime_map: dict[int, str] = {}

        self.is_trained = False

    def search_number_of_clusters(
        self,
        x_train: np.ndarray,
        minimum_clusters: int = 2,
        maximum_clusters: int = 8,
    ) -> pd.DataFrame:
        """
        Testa diferentes valores de K.

        A escolha principal usa Silhouette Score.
        Davies-Bouldin e Calinski-Harabasz são usados
        como métricas complementares.
        """

        if minimum_clusters < 2:
            raise ValueError(
                "minimum_clusters deve ser pelo menos 2."
            )

        if maximum_clusters < minimum_clusters:
            raise ValueError(
                "maximum_clusters deve ser maior ou igual "
                "a minimum_clusters."
            )

        x_scaled = self.scaler.fit_transform(x_train)

        results: list[dict[str, float | int]] = []

        for number_of_clusters in range(
            minimum_clusters,
            maximum_clusters + 1,
        ):
            candidate = KMeans(
                n_clusters=number_of_clusters,
                init="k-means++",
                n_init=30,
                max_iter=1000,
                tol=1e-5,
                random_state=self.random_state,
                algorithm="lloyd",
            )

            labels = candidate.fit_predict(x_scaled)

            results.append(
                {
                    "k": number_of_clusters,
                    "inertia": float(candidate.inertia_),
                    "silhouette": float(
                        silhouette_score(
                            x_scaled,
                            labels,
                        )
                    ),
                    "calinski_harabasz": float(
                        calinski_harabasz_score(
                            x_scaled,
                            labels,
                        )
                    ),
                    "davies_bouldin": float(
                        davies_bouldin_score(
                            x_scaled,
                            labels,
                        )
                    ),
                }
            )

        result_table = pd.DataFrame(results)

        best_row = result_table.sort_values(
            by=[
                "silhouette",
                "davies_bouldin",
                "calinski_harabasz",
            ],
            ascending=[
                False,
                True,
                False,
            ],
        ).iloc[0]

        self.best_number_of_clusters = int(
            best_row["k"]
        )

        return result_table.sort_values(
            by="k"
        ).reset_index(drop=True)

    def train(
        self,
        x_train: np.ndarray,
        number_of_clusters: int | None = None,
        anomaly_percentile: float = 97.5,
    ) -> None:
        selected_clusters = (
            number_of_clusters
            if number_of_clusters is not None
            else self.best_number_of_clusters
        )

        if selected_clusters is None:
            raise RuntimeError(
                "Execute search_number_of_clusters() "
                "ou informe number_of_clusters."
            )

        x_scaled = self.scaler.fit_transform(x_train)

        self.model = KMeans(
            n_clusters=selected_clusters,
            init="k-means++",
            n_init=50,
            max_iter=1500,
            tol=1e-6,
            random_state=self.random_state,
            algorithm="lloyd",
        )

        labels = self.model.fit_predict(x_scaled)

        distances = self.model.transform(x_scaled)

        assigned_distances = distances[
            np.arange(len(x_scaled)),
            labels,
        ]

        self.anomaly_threshold = float(
            np.percentile(
                assigned_distances,
                anomaly_percentile,
            )
        )

        self.metrics = ClusteringMetrics(
            number_of_clusters=selected_clusters,
            inertia=float(self.model.inertia_),
            silhouette=float(
                silhouette_score(
                    x_scaled,
                    labels,
                )
            ),
            calinski_harabasz=float(
                calinski_harabasz_score(
                    x_scaled,
                    labels,
                )
            ),
            davies_bouldin=float(
                davies_bouldin_score(
                    x_scaled,
                    labels,
                )
            ),
        )

        self.is_trained = True

    def predict_clusters(
        self,
        x: np.ndarray,
    ) -> np.ndarray:
        self._check_is_trained()

        assert self.model is not None

        x_scaled = self.scaler.transform(x)

        return self.model.predict(x_scaled)

    def distance_to_assigned_centroid(
        self,
        x: np.ndarray,
    ) -> np.ndarray:
        self._check_is_trained()

        assert self.model is not None

        x_scaled = self.scaler.transform(x)
        labels = self.model.predict(x_scaled)
        distances = self.model.transform(x_scaled)

        return distances[
            np.arange(len(x_scaled)),
            labels,
        ]

    def anomaly_scores(
        self,
        x: np.ndarray,
    ) -> np.ndarray:
        self._check_is_trained()

        assert self.anomaly_threshold is not None

        distances = self.distance_to_assigned_centroid(x)

        return distances / self.anomaly_threshold

    def detect_anomalies(
        self,
        x: np.ndarray,
    ) -> np.ndarray:
        return (
            self.anomaly_scores(x) > 1.0
        ).astype(int)

    def get_centroids(
        self,
        feature_names: list[str],
    ) -> pd.DataFrame:
        """
        Retorna os centroides na unidade original
        dos sensores.
        """

        self._check_is_trained()

        assert self.model is not None

        original_centers = self.scaler.inverse_transform(
            self.model.cluster_centers_
        )

        centers = pd.DataFrame(
            original_centers,
            columns=feature_names,
        )

        centers.insert(
            0,
            "cluster",
            np.arange(len(centers)),
        )

        return centers

    def infer_regime_names(
        self,
        centroids: pd.DataFrame,
    ) -> dict[int, str]:
        """
        Nomeia os clusters a partir dos centroides.

        Os nomes não são usados no treinamento.
        Eles são atribuídos apenas após o K-means
        descobrir os grupos.
        """

        regime_map: dict[int, str] = {}

        for _, row in centroids.iterrows():
            cluster = int(row["cluster"])

            rpm = row["rotation_speed_rpm"]
            temperature = row["exhaust_temperature_c"]
            vibration = row["vibration_mm_s"]
            torque = row["torque_nm"]
            fuel_flow = row["fuel_flow_kg_h"]
            efficiency = row["efficiency_pct"]

            if (
                vibration > 6.0
                and temperature > 690.0
                and efficiency < 77.0
            ):
                regime_name = "instável"

            elif (
                rpm > 8200.0
                and torque > 820.0
                and fuel_flow > 360.0
            ):
                regime_name = "alta_carga"

            elif (
                rpm < 5500.0
                and fuel_flow < 230.0
                and torque < 520.0
            ):
                regime_name = "econômico"

            else:
                regime_name = "nominal"

            regime_map[cluster] = regime_name

        self.cluster_regime_map = regime_map

        return regime_map

    def predict_regimes(
        self,
        x: np.ndarray,
    ) -> list[TurbinePrediction]:
        self._check_is_trained()

        clusters = self.predict_clusters(x)
        distances = self.distance_to_assigned_centroid(x)
        scores = self.anomaly_scores(x)
        anomalies = scores > 1.0

        predictions: list[TurbinePrediction] = []

        for cluster, distance, score, is_anomaly in zip(
            clusters,
            distances,
            scores,
            anomalies,
        ):
            regime_name = self.cluster_regime_map.get(
                int(cluster),
                f"cluster_{int(cluster)}",
            )

            predictions.append(
                TurbinePrediction(
                    cluster=int(cluster),
                    regime_name=regime_name,
                    distance_to_centroid=float(distance),
                    anomaly_score=float(score),
                    is_anomaly=bool(is_anomaly),
                )
            )

        return predictions

    def build_cluster_profile(
        self,
        x: np.ndarray,
        feature_names: list[str],
        true_regimes: np.ndarray | None = None,
    ) -> pd.DataFrame:
        clusters = self.predict_clusters(x)
        distances = self.distance_to_assigned_centroid(x)
        anomaly_scores = self.anomaly_scores(x)
        anomalies = self.detect_anomalies(x)

        data = pd.DataFrame(
            x,
            columns=feature_names,
        )

        data["cluster"] = clusters
        data["distance_to_centroid"] = distances
        data["anomaly_score"] = anomaly_scores
        data["is_anomaly"] = anomalies

        if true_regimes is not None:
            data["true_regime"] = true_regimes

        aggregation: dict[str, Any] = {
            feature: "mean"
            for feature in feature_names
        }

        aggregation.update(
            {
                "distance_to_centroid": "mean",
                "anomaly_score": "mean",
                "is_anomaly": "mean",
            }
        )

        profile = (
            data
            .groupby("cluster")
            .agg(aggregation)
            .reset_index()
        )

        counts = data["cluster"].value_counts()

        profile.insert(
            1,
            "samples",
            profile["cluster"].map(counts),
        )

        profile["regime_name"] = profile[
            "cluster"
        ].map(self.cluster_regime_map)

        profile = profile.rename(
            columns={
                "is_anomaly": "anomaly_rate",
            }
        )

        return profile

    def evaluate_against_known_regimes(
        self,
        x: np.ndarray,
        true_regimes: np.ndarray,
    ) -> dict[str, Any]:
        """
        Avaliação didática posterior.

        Os rótulos reais não participam do treino.
        """

        clusters = self.predict_clusters(x)

        adjusted_rand = adjusted_rand_score(
            true_regimes,
            clusters,
        )

        mapped_predictions = np.array(
            [
                self.cluster_regime_map.get(
                    int(cluster),
                    f"cluster_{cluster}",
                )
                for cluster in clusters
            ]
        )

        labels = [
            "econômico",
            "nominal",
            "alta_carga",
            "instável",
        ]

        matrix = confusion_matrix(
            true_regimes,
            mapped_predictions,
            labels=labels,
        )

        accuracy = float(
            np.mean(
                true_regimes
                == mapped_predictions
            )
        )

        return {
            "adjusted_rand_index": float(
                adjusted_rand
            ),
            "mapped_accuracy": accuracy,
            "confusion_matrix": matrix,
            "labels": labels,
        }

    def create_pca_projection(
        self,
        x: np.ndarray,
        true_regimes: np.ndarray | None = None,
    ) -> tuple[pd.DataFrame, np.ndarray]:
        x_scaled = self.scaler.transform(x)

        pca = PCA(
            n_components=2,
            random_state=self.random_state,
        )

        projection = pca.fit_transform(x_scaled)
        clusters = self.predict_clusters(x)

        result = pd.DataFrame(
            {
                "principal_component_1": projection[:, 0],
                "principal_component_2": projection[:, 1],
                "cluster": clusters,
                "regime_name": [
                    self.cluster_regime_map.get(
                        int(cluster),
                        f"cluster_{cluster}",
                    )
                    for cluster in clusters
                ],
            }
        )

        if true_regimes is not None:
            result["true_regime"] = true_regimes

        return result, pca.explained_variance_ratio_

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
                "scaler": self.scaler,
                "model": self.model,
                "best_number_of_clusters": (
                    self.best_number_of_clusters
                ),
                "anomaly_threshold": (
                    self.anomaly_threshold
                ),
                "cluster_regime_map": (
                    self.cluster_regime_map
                ),
                "metrics": self.metrics,
            },
            path,
        )

    def _check_is_trained(self) -> None:
        if not self.is_trained:
            raise RuntimeError(
                "O modelo K-means ainda não foi treinado."
            )


def generate_turbine_regime_dataset(
    samples_per_regime: int = 1500,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Gera quatro regimes operacionais fisicamente distintos.

    O rótulo true_regime será usado apenas para verificar
    se o K-means recuperou os grupos corretos.
    """

    rng = np.random.default_rng(random_state)

    regime_parameters = {
        "econômico": {
            "rotation_speed_rpm": (4800.0, 280.0),
            "exhaust_temperature_c": (505.0, 22.0),
            "compressor_pressure_bar": (12.5, 0.9),
            "vibration_mm_s": (2.0, 0.45),
            "torque_nm": (410.0, 35.0),
            "fuel_flow_kg_h": (185.0, 18.0),
            "air_flow_kg_s": (21.0, 1.5),
            "efficiency_pct": (88.0, 1.8),
        },
        "nominal": {
            "rotation_speed_rpm": (6800.0, 320.0),
            "exhaust_temperature_c": (610.0, 24.0),
            "compressor_pressure_bar": (18.0, 1.0),
            "vibration_mm_s": (3.2, 0.55),
            "torque_nm": (650.0, 45.0),
            "fuel_flow_kg_h": (280.0, 22.0),
            "air_flow_kg_s": (31.0, 1.8),
            "efficiency_pct": (91.0, 1.4),
        },
        "alta_carga": {
            "rotation_speed_rpm": (8900.0, 360.0),
            "exhaust_temperature_c": (705.0, 28.0),
            "compressor_pressure_bar": (23.5, 1.2),
            "vibration_mm_s": (4.4, 0.70),
            "torque_nm": (900.0, 55.0),
            "fuel_flow_kg_h": (405.0, 28.0),
            "air_flow_kg_s": (42.0, 2.1),
            "efficiency_pct": (86.0, 1.9),
        },
        "instável": {
            "rotation_speed_rpm": (7600.0, 520.0),
            "exhaust_temperature_c": (755.0, 42.0),
            "compressor_pressure_bar": (16.0, 2.3),
            "vibration_mm_s": (7.8, 1.10),
            "torque_nm": (590.0, 90.0),
            "fuel_flow_kg_h": (370.0, 45.0),
            "air_flow_kg_s": (28.0, 3.8),
            "efficiency_pct": (70.0, 3.5),
        },
    }

    frames: list[pd.DataFrame] = []

    for regime_name, parameters in (
        regime_parameters.items()
    ):
        regime_data: dict[str, np.ndarray] = {}

        for feature_name, (
            mean,
            standard_deviation,
        ) in parameters.items():
            regime_data[feature_name] = rng.normal(
                loc=mean,
                scale=standard_deviation,
                size=samples_per_regime,
            )

        frame = pd.DataFrame(regime_data)
        frame["true_regime"] = regime_name

        frames.append(frame)

    dataset = pd.concat(
        frames,
        ignore_index=True,
    )

    # Pequenas correlações físicas adicionais.
    dataset["thermal_load_index"] = (
        dataset["exhaust_temperature_c"]
        * dataset["fuel_flow_kg_h"]
        / 100_000.0
    )

    dataset["mechanical_stress_index"] = (
        dataset["torque_nm"]
        * dataset["vibration_mm_s"]
        / 1000.0
    )

    dataset = dataset.sample(
        frac=1.0,
        random_state=random_state,
    ).reset_index(drop=True)

    return dataset


def main() -> None:
    print(f"Python usado: {sys.executable}")

    dataset = generate_turbine_regime_dataset(
        samples_per_regime=1500,
        random_state=42,
    )

    feature_names = [
        "rotation_speed_rpm",
        "exhaust_temperature_c",
        "compressor_pressure_bar",
        "vibration_mm_s",
        "torque_nm",
        "fuel_flow_kg_h",
        "air_flow_kg_s",
        "efficiency_pct",
        "thermal_load_index",
        "mechanical_stress_index",
    ]

    x = dataset[feature_names].to_numpy()
    true_regimes = dataset[
        "true_regime"
    ].to_numpy()

    print("\nDataset de regimes da turbina:")
    print(f"Amostras: {len(dataset)}")
    print(f"Variáveis: {len(feature_names)}")

    print("\nDistribuição real dos regimes:")
    print(
        dataset["true_regime"]
        .value_counts()
        .sort_index()
        .to_string()
    )

    (
        x_train,
        x_test,
        regimes_train,
        regimes_test,
    ) = train_test_split(
        x,
        true_regimes,
        test_size=0.25,
        random_state=42,
        stratify=true_regimes,
    )

    print("\nDivisão dos dados:")
    print(f"Treinamento: {len(x_train)}")
    print(f"Teste:       {len(x_test)}")

    model = TurbineRegimeKMeans(
        random_state=42,
    )

    print("\nSelecionando número de clusters...")

    cluster_search = model.search_number_of_clusters(
        x_train=x_train,
        minimum_clusters=2,
        maximum_clusters=8,
    )

    print(
        cluster_search.to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        )
    )

    print(
        "\nMelhor número de clusters: "
        f"{model.best_number_of_clusters}"
    )

    print("\nTreinando K-means final...")

    model.train(
        x_train=x_train,
        anomaly_percentile=97.5,
    )

    assert model.metrics is not None

    print("\nMétricas internas:")
    print(
        f"Clusters:           "
        f"{model.metrics.number_of_clusters}"
    )
    print(
        f"Inertia:            "
        f"{model.metrics.inertia:.4f}"
    )
    print(
        f"Silhouette:         "
        f"{model.metrics.silhouette:.4f}"
    )
    print(
        f"Calinski-Harabasz:  "
        f"{model.metrics.calinski_harabasz:.4f}"
    )
    print(
        f"Davies-Bouldin:     "
        f"{model.metrics.davies_bouldin:.4f}"
    )
    print(
        f"Limiar de anomalia: "
        f"{model.anomaly_threshold:.4f}"
    )

    centroids = model.get_centroids(
        feature_names
    )

    regime_map = model.infer_regime_names(
        centroids
    )

    centroids["regime_name"] = centroids[
        "cluster"
    ].map(regime_map)

    print("\nCentroides descobertos:")
    print(
        centroids[
            [
                "cluster",
                "regime_name",
                "rotation_speed_rpm",
                "exhaust_temperature_c",
                "compressor_pressure_bar",
                "vibration_mm_s",
                "torque_nm",
                "fuel_flow_kg_h",
                "air_flow_kg_s",
                "efficiency_pct",
            ]
        ].to_string(
            index=False,
            float_format=lambda value: f"{value:.2f}",
        )
    )

    print("\nMapeamento dos clusters:")

    for cluster, regime_name in sorted(
        regime_map.items()
    ):
        print(
            f"Cluster {cluster}: {regime_name}"
        )

    train_profile = model.build_cluster_profile(
        x=x_train,
        feature_names=feature_names,
        true_regimes=regimes_train,
    )

    print("\nPerfil dos clusters no treinamento:")
    print(
        train_profile.to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        )
    )

    evaluation = model.evaluate_against_known_regimes(
        x=x_test,
        true_regimes=regimes_test,
    )

    print("\nAvaliação posterior no teste:")
    print(
        "Adjusted Rand Index: "
        f"{evaluation['adjusted_rand_index']:.4f}"
    )
    print(
        "Acurácia após nomear clusters: "
        f"{evaluation['mapped_accuracy']:.4f}"
    )

    print("\nMatriz de confusão:")
    print(
        pd.DataFrame(
            evaluation["confusion_matrix"],
            index=[
                f"real_{label}"
                for label in evaluation["labels"]
            ],
            columns=[
                f"prev_{label}"
                for label in evaluation["labels"]
            ],
        ).to_string()
    )

    test_predictions = model.predict_regimes(
        x_test
    )

    print("\nPrimeiras previsões operacionais:")

    for index, prediction in enumerate(
        test_predictions[:15],
        start=1,
    ):
        print(
            f"{index:02d} | "
            f"real={regimes_test[index - 1]:11} | "
            f"cluster={prediction.cluster} | "
            f"regime={prediction.regime_name:11} | "
            f"distância={prediction.distance_to_centroid:.4f} | "
            f"score_anomalia={prediction.anomaly_score:.4f} | "
            f"anômala={prediction.is_anomaly}"
        )

    anomaly_flags = model.detect_anomalies(
        x_test
    )
    
    print("\nAnálise de anomalias:")
    print(
        f"Anomalias detectadas: "
        f"{anomaly_flags.sum()}"
    )
    print(
        f"Taxa de anomalias: "
        f"{anomaly_flags.mean():.2%}"
    )

    projection, explained_variance = (
        model.create_pca_projection(
            x=x_test,
            true_regimes=regimes_test,
        )
    )

    print("\nVariância explicada pelo PCA:")
    print(
        f"Componente 1: "
        f"{explained_variance[0]:.2%}"
    )
    print(
        f"Componente 2: "
        f"{explained_variance[1]:.2%}"
    )
    print(
        f"Total em 2D: "
        f"{explained_variance.sum():.2%}"
    )

    artifacts_directory = Path("artifacts")
    artifacts_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    projection_path = (
        artifacts_directory
        / "turbine_regimes_pca.csv"
    )

    centroids_path = (
        artifacts_directory
        / "turbine_regime_centroids.csv"
    )

    model_path = (
        artifacts_directory
        / "turbine_regime_kmeans.joblib"
    )

    projection.to_csv(
        projection_path,
        index=False,
    )

    centroids.to_csv(
        centroids_path,
        index=False,
    )

    model.save(model_path)

    print("\nArtefatos salvos:")
    print(f"Projeção PCA: {projection_path}")
    print(f"Centroides:   {centroids_path}")
    print(f"Modelo:       {model_path}")


if __name__ == "__main__":
    main()