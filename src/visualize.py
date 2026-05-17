import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from src.models import ModelResults

logger = logging.getLogger(__name__)


def _setup_style() -> None:
    sns.set_style("whitegrid")
    plt.rcParams.update({"figure.dpi": 150, "savefig.dpi": 150})


def plot_confusion_matrices(
    results: ModelResults,
    output_dir: Path,
) -> None:
    _setup_style()
    model_names = list(results.keys())
    n_models = len(model_names)

    fig, axes = plt.subplots(1, n_models, figsize=(5 * n_models, 4))
    if n_models == 1:
        axes = [axes]

    for ax, name in zip(axes, model_names):
        cm = results[name].confusion
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            ax=ax,
            xticklabels=["Negative", "Positive"],
            yticklabels=["Negative", "Positive"],
        )
        ax.set_title(f"{name}", fontsize=11, fontweight="bold")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")

    plt.suptitle("Confusion Matrices Comparison", fontsize=13, fontweight="bold")
    plt.tight_layout()
    path = output_dir / "confusion_matrices.png"
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    logger.info("Saved: %s", path)


def plot_accuracy_comparison(
    results: ModelResults,
    output_dir: Path,
) -> None:
    _setup_style()
    model_names = list(results.keys())
    accuracies = [results[n].accuracy for n in model_names]

    colors = sns.color_palette("husl", n_colors=len(model_names))
    x = np.arange(len(model_names))

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(x, accuracies, color=colors, width=0.5, edgecolor="black")

    for bar, acc in zip(bars, accuracies):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 0.005,
            f"{acc:.4f}",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )

    ax.set_xticks(x)
    ax.set_xticklabels(model_names, fontsize=10)
    ax.set_ylabel("Accuracy", fontsize=12)
    ax.set_title("Model Accuracy Comparison", fontsize=14, fontweight="bold")
    ax.set_ylim(0, 1)
    ax.axhline(y=0.5, color="gray", linestyle="--", alpha=0.5)

    plt.tight_layout()
    path = output_dir / "accuracy_comparison.png"
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    logger.info("Saved: %s", path)


def plot_metrics_heatmap(
    results: ModelResults,
    output_dir: Path,
) -> None:
    _setup_style()
    model_names = list(results.keys())

    metrics_data = {
        "Accuracy": [results[n].accuracy for n in model_names],
        "Precision": [results[n].precision for n in model_names],
        "Recall": [results[n].recall for n in model_names],
        "F1-Score": [results[n].f1 for n in model_names],
    }

    data_matrix = np.array(list(metrics_data.values()))
    fig, ax = plt.subplots(figsize=(8, 5))

    sns.heatmap(
        data_matrix,
        annot=True,
        fmt=".4f",
        cmap="YlOrRd",
        ax=ax,
        xticklabels=model_names,
        yticklabels=list(metrics_data.keys()),
        cbar_kws={"label": "Score"},
    )

    ax.set_title("Classification Metrics Comparison", fontsize=14, fontweight="bold")
    plt.tight_layout()
    path = output_dir / "metrics_heatmap.png"
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    logger.info("Saved: %s", path)


def generate_all_plots(
    results: ModelResults,
    output_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Generating all plots ...")

    plot_confusion_matrices(results, output_dir)
    plot_accuracy_comparison(results, output_dir)
    plot_metrics_heatmap(results, output_dir)

    logger.info("All plots saved to %s", output_dir)
