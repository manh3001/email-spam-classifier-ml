"""Draw the README charts from a training run's metrics.json."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).resolve().parents[1]

INK, MUTED, AXIS = "#191919", "#666666", "#c2c2c2"
SELECTED, BASELINE = "#257de0", "#c2c2c2"
SHARE_CMAP = LinearSegmentedColormap.from_list("share", ["#f4f9ff", "#cce3fd", "#257de0"])

MODEL_NAMES = {
    "naive_bayes": "Naive Bayes",
    "logistic_regression": "Logistic Regression",
    "logistic_regression_ngrams": "Logistic Regression + n-grams",
}
PANELS = {"spam_f1": "Spam F1", "spam_precision": "Precision", "spam_recall": "Recall"}


def plot_comparison(metrics: dict, path: Path) -> None:
    """One panel per score, one bar per model, with the selected model in blue."""
    models = list(metrics["cv"])
    colors = [SELECTED if m == metrics["best_model"] else BASELINE for m in models]
    fig, axes = plt.subplots(1, len(PANELS), figsize=(10, 2.6), sharey=True)
    for ax, (key, title) in zip(axes, PANELS.items()):
        values = [metrics["cv"][m][key] for m in models]
        ax.barh(range(len(models)), values, height=0.45, color=colors)
        for y, value in enumerate(values):
            ax.text(value + 0.02, y, f"{value:.3f}", va="center", color=INK, fontsize=10)
        ax.set_title(title, loc="left", color=INK, fontsize=11)
        ax.set_xlim(0, 1.2)
        ax.set_xticks([])
        ax.tick_params(axis="y", length=0, labelsize=10, labelcolor=INK)
        ax.spines[["top", "right", "bottom"]].set_visible(False)
        ax.spines["left"].set_color(AXIS)
    axes[0].set_yticks(range(len(models)), [MODEL_NAMES.get(m, m) for m in models])
    axes[0].invert_yaxis()
    fig.suptitle("5-fold cross-validation on the training split (selected model in blue)",
                 x=0.01, ha="left", color=MUTED, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)


def plot_confusion(metrics: dict, path: Path) -> None:
    """Counts per actual class, shaded by their share of that class."""
    cm = metrics["confusion_matrix"]
    counts = [[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]]
    shares = [[n / max(1, sum(row)) for n in row] for row in counts]
    fig, ax = plt.subplots(figsize=(4.6, 3.8))
    ax.pcolormesh(shares, cmap=SHARE_CMAP, vmin=0, vmax=1, edgecolors="white", linewidth=3)
    for y, row in enumerate(counts):
        for x, count in enumerate(row):
            color = "white" if shares[y][x] > 0.75 else INK
            ax.text(x + 0.5, y + 0.45, f"{count:,}", ha="center", va="center",
                    color=color, fontsize=18, fontweight="semibold")
            ax.text(x + 0.5, y + 0.68, f"{shares[y][x]:.1%} of actual {('ham', 'spam')[y]}",
                    ha="center", va="center", color=color, fontsize=9)
    ax.set_xticks([0.5, 1.5], ["Predicted ham", "Predicted spam"])
    ax.set_yticks([0.5, 1.5], ["Actual ham", "Actual spam"])
    ax.tick_params(length=0, labelsize=10, labelcolor=INK)
    ax.invert_yaxis()
    ax.spines[:].set_visible(False)
    ax.set_title("Held-out test messages", loc="left", color=MUTED, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", type=Path, default=ROOT / "models" / "metrics.json")
    parser.add_argument("--out", type=Path, default=ROOT / "docs" / "images")
    args = parser.parse_args(argv)

    metrics = json.loads(args.metrics.read_text(encoding="utf-8"))
    args.out.mkdir(parents=True, exist_ok=True)
    plot_comparison(metrics, args.out / "model-comparison.png")
    plot_confusion(metrics, args.out / "confusion-matrix.png")


if __name__ == "__main__":
    main()
