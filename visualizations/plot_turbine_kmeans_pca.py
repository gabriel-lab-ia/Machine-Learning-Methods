from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUT_CSV = PROJECT_ROOT / "artifacts" / "turbine_regimes_pca.csv"
OUTPUT_IMAGE = PROJECT_ROOT / "artifacts" / "turbine_kmeans_pca_clusters.png"

REQUIRED_COLUMNS = {
    "principal_component_1",
    "principal_component_2",
    "regime_name",
}

REGIME_COLORS = {
    "econômico": "#2ca02c",
    "nominal": "#1f77b4",
    "alta_carga": "#ff7f0e",
    "instável": "#d62728",
}


def validate_input(csv_path: Path) -> pd.DataFrame:
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Arquivo de entrada não encontrado: {csv_path}. "
            "Execute o experimento de regimes de turbina antes de gerar a visualização."
        )

    data = pd.read_csv(csv_path)
    missing_columns = sorted(REQUIRED_COLUMNS.difference(data.columns))
    if missing_columns:
        columns = ", ".join(missing_columns)
        raise ValueError(
            f"O CSV {csv_path} não contém as colunas obrigatórias: {columns}."
        )

    return data


def main() -> None:
    data = validate_input(INPUT_CSV)

    OUTPUT_IMAGE.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 7))

    regimes = sorted(data["regime_name"].dropna().unique())
    for regime in regimes:
        regime_data = data[data["regime_name"] == regime]
        ax.scatter(
            regime_data["principal_component_1"],
            regime_data["principal_component_2"],
            label=regime,
            color=REGIME_COLORS.get(regime),
            alpha=0.68,
            s=42,
            edgecolors="none",
        )

    ax.set_title("K-means Clustering of Turbine Operating Regimes in PCA Space")
    ax.set_xlabel("Principal Component 1")
    ax.set_ylabel("Principal Component 2")
    ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.35)
    ax.legend(title="Operating Regime", frameon=True)

    fig.tight_layout()
    fig.savefig(OUTPUT_IMAGE, dpi=200)
    plt.close(fig)

    print(f"Imagem gerada em: {OUTPUT_IMAGE}")


if __name__ == "__main__":
    main()
