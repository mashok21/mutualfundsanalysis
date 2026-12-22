"""Create fictional fund characteristics and plot their similarity."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from mutual_fund_ml.pca import fit_pca_model
from mutual_fund_ml.clustering import fit_kmeans_model


def main():
    rng = np.random.default_rng(21)
    centers = [[70, 16, 30], [40, 27, 95], [18, 40, 45]]
    frame = pd.DataFrame(
        np.vstack([rng.normal(row, [8, 5, 14], (30, 3)) for row in centers]),
        columns=["large_cap_pct", "top_ten_pct", "turnover_pct"],
    ).clip(lower=0).round(2)
    folder = Path(__file__).resolve().parent
    frame.to_csv(folder / "fictional_funds.csv", index=False)
    scaled = pd.DataFrame(StandardScaler().fit_transform(frame), columns=frame.columns)
    pca, _, variance = fit_pca_model(scaled, n_components=2)
    scores = pca.transform(scaled)
    _, labels, _ = fit_kmeans_model(scores, k=3)
    print(frame.groupby(labels).mean().round(1))

    fig, ax = plt.subplots(figsize=(9, 4.6), layout="constrained")
    for group, color in enumerate(["#007a72", "#be5722", "#324e89"]):
        points = scores[labels == group]
        ax.scatter(*points.T, color=color, s=45, alpha=0.85, label=f"Group {group}")
    for i, axis in enumerate([ax.set_xlabel, ax.set_ylabel]):
        axis(f"Component {i+1} ({variance.Variance_Explained_Pct[i]:.1f}% of variance)")
    ax.set_title("Portfolio similarities across 90 fictional funds", loc="left",
                 fontsize=16, weight="bold", pad=16, color="#123446")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1, 1))
    fig.savefig(folder / "groups.png", dpi=150)


if __name__ == "__main__":
    main()
