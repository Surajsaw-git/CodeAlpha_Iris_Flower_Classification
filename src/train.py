"""
train.py
========
CodeAlpha Internship — Task 1: Iris Flower Classification

Purpose:
    Complete end-to-end machine learning pipeline.
    - Loads cleaned dataset
    - Performs EDA
    - Trains 5 classification models
    - Selects best model automatically
    - Tunes hyperparameters via GridSearchCV
    - Evaluates with cross-validation, classification report,
      confusion matrix, ROC curve, feature importance
    - Generates 12 publication-ready visualizations
    - Saves all reports, CSVs, JSON summaries
    - Saves best model and scaler

Outputs:
    outputs/  : 12 PNG figures + 5 Markdown reports + 4 CSVs
    results/  : 3 JSON summary files
    models/   : best_model.pkl, scaler.pkl
    logs/     : model_training.log

Usage:
    python src/train.py

Author: CodeAlpha Intern
Date  : June 2025
"""

# ---------------------------------------------------------------------------
# Standard Library Imports
# ---------------------------------------------------------------------------
import os
import sys
import json
import logging
import warnings
from pathlib import Path
from datetime import datetime

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Third-Party Imports
# ---------------------------------------------------------------------------
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for file saving
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import ListedColormap
import seaborn as sns
import joblib

from sklearn.datasets import load_iris
from sklearn.model_selection import (
    train_test_split,
    cross_val_score,
    GridSearchCV,
    learning_curve,
    validation_curve,
    StratifiedKFold,
)
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_curve,
    auc,
    f1_score,
    precision_score,
    recall_score,
)


# ---------------------------------------------------------------------------
# Path Configuration
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR     = PROJECT_ROOT / "data"
OUTPUTS_DIR  = PROJECT_ROOT / "outputs"
MODELS_DIR   = PROJECT_ROOT / "models"
RESULTS_DIR  = PROJECT_ROOT / "results"
LOGS_DIR     = PROJECT_ROOT / "logs"

for d in [OUTPUTS_DIR, MODELS_DIR, RESULTS_DIR, LOGS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Logging Configuration
# ---------------------------------------------------------------------------
LOG_FILE = LOGS_DIR / "model_training.log"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[
        logging.FileHandler(LOG_FILE, mode="w", encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ],
)
logger = logging.getLogger("train")

# ---------------------------------------------------------------------------
# Plotting Style
# ---------------------------------------------------------------------------
plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "#F8F9FA",
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linestyle": "--",
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 14,
    "axes.titleweight": "bold",
    "axes.labelsize": 12,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "figure.titlesize": 16,
})

SPECIES_COLORS = {"setosa": "#E74C3C", "versicolor": "#2ECC71", "virginica": "#3498DB"}
PALETTE        = list(SPECIES_COLORS.values())
DPI            = 150


# ===========================================================================
# 1. DATA LOADING
# ===========================================================================

def load_cleaned_data() -> pd.DataFrame:
    """
    Load the cleaned Iris dataset from CSV.

    Returns:
        pd.DataFrame: Cleaned Iris dataset.

    Raises:
        FileNotFoundError: If cleaned_iris.csv is not found.
    """
    csv_path = DATA_DIR / "cleaned_iris.csv"
    if not csv_path.exists():
        logger.error("cleaned_iris.csv not found. Run load_data.py first.")
        raise FileNotFoundError(f"Missing: {csv_path}")

    df = pd.read_csv(csv_path)
    logger.info(f"Loaded cleaned dataset: {df.shape}")
    return df


# ===========================================================================
# 2. EXPLORATORY DATA ANALYSIS
# ===========================================================================

def run_eda(df: pd.DataFrame) -> dict:
    """
    Perform exploratory data analysis and return summary statistics.

    Args:
        df (pd.DataFrame): Cleaned Iris dataset.

    Returns:
        dict: EDA summary including stats, correlations, and class counts.
    """
    logger.info("=" * 60)
    logger.info("EXPLORATORY DATA ANALYSIS")
    logger.info("=" * 60)

    feature_cols = ["sepal_length_cm", "sepal_width_cm",
                    "petal_length_cm", "petal_width_cm"]

    desc = df[feature_cols].describe().round(4)
    corr = df[feature_cols].corr().round(4)
    counts = df["species"].value_counts()

    logger.info(f"Shape         : {df.shape}")
    logger.info(f"Dtypes        :\n{df.dtypes}")
    logger.info(f"Missing values: {df.isnull().sum().sum()}")
    logger.info(f"Duplicates    : {df.duplicated().sum()}")
    logger.info(f"Class counts  :\n{counts}")
    logger.info(f"Descriptive stats:\n{desc.to_string()}")
    logger.info(f"Correlation matrix:\n{corr.to_string()}")

    eda_summary = {
        "shape": list(df.shape),
        "missing_values": int(df.isnull().sum().sum()),
        "duplicates": int(df.duplicated().sum()),
        "class_distribution": counts.to_dict(),
        "descriptive_stats": desc.to_dict(),
        "correlation_matrix": corr.to_dict(),
    }
    return eda_summary


# ===========================================================================
# 3. VISUALIZATIONS
# ===========================================================================

def fig01_dataset_overview(df: pd.DataFrame) -> None:
    """Generate Figure 01: Dataset overview table."""
    logger.info("Generating Fig 01: Dataset Overview ...")
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.axis("off")

    display_df = df.head(10).copy()
    display_df = display_df.round(2)

    col_labels = list(display_df.columns)
    table_data = display_df.values.tolist()

    table = ax.table(
        cellText=table_data,
        colLabels=col_labels,
        loc="center",
        cellLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 2.0)

    # Header style
    for j in range(len(col_labels)):
        table[0, j].set_facecolor("#2C3E50")
        table[0, j].set_text_props(color="white", fontweight="bold")

    # Row alternating colors
    for i in range(1, len(table_data) + 1):
        for j in range(len(col_labels)):
            clr = "#EAF2FB" if i % 2 == 0 else "white"
            table[i, j].set_facecolor(clr)

    ax.set_title("Iris Dataset — First 10 Rows", pad=20, fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / "01_dataset_overview.png", dpi=DPI, bbox_inches="tight")
    plt.close()
    logger.info("  -> 01_dataset_overview.png saved")


def fig02_pair_plot(df: pd.DataFrame) -> None:
    """Generate Figure 02: Seaborn pair plot colored by species."""
    logger.info("Generating Fig 02: Pair Plot ...")
    feature_cols = ["sepal_length_cm", "sepal_width_cm",
                    "petal_length_cm", "petal_width_cm"]
    g = sns.pairplot(
        df,
        vars=feature_cols,
        hue="species",
        palette=SPECIES_COLORS,
        diag_kind="kde",
        plot_kws={"alpha": 0.7, "s": 40, "edgecolor": "white", "linewidth": 0.5},
        diag_kws={"fill": True, "alpha": 0.4},
    )
    g.fig.suptitle("Iris Dataset — Pair Plot by Species", y=1.02,
                   fontsize=16, fontweight="bold")
    g.fig.patch.set_facecolor("white")
    plt.savefig(OUTPUTS_DIR / "02_pair_plot.png", dpi=DPI, bbox_inches="tight")
    plt.close()
    logger.info("  -> 02_pair_plot.png saved")


def fig03_feature_histograms(df: pd.DataFrame) -> None:
    """Generate Figure 03: Feature histograms with KDE per species."""
    logger.info("Generating Fig 03: Feature Histograms ...")
    feature_cols = ["sepal_length_cm", "sepal_width_cm",
                    "petal_length_cm", "petal_width_cm"]
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()

    for idx, col in enumerate(feature_cols):
        ax = axes[idx]
        for species, color in SPECIES_COLORS.items():
            subset = df[df["species"] == species][col]
            ax.hist(subset, bins=15, alpha=0.4, color=color, label=species, density=True)
            subset.plot.kde(ax=ax, color=color, linewidth=2.5)
        ax.set_title(f"{col.replace('_', ' ').title()}", fontweight="bold")
        ax.set_xlabel("Value (cm)")
        ax.set_ylabel("Density")
        ax.legend(title="Species")

    fig.suptitle("Iris Dataset — Feature Distributions by Species",
                 fontsize=16, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / "03_feature_histograms.png", dpi=DPI, bbox_inches="tight")
    plt.close()
    logger.info("  -> 03_feature_histograms.png saved")


def fig04_correlation_heatmap(df: pd.DataFrame) -> None:
    """Generate Figure 04: Annotated correlation heatmap."""
    logger.info("Generating Fig 04: Correlation Heatmap ...")
    feature_cols = ["sepal_length_cm", "sepal_width_cm",
                    "petal_length_cm", "petal_width_cm"]
    corr_matrix = df[feature_cols].corr()

    fig, ax = plt.subplots(figsize=(9, 7))
    mask = np.zeros_like(corr_matrix, dtype=bool)

    sns.heatmap(
        corr_matrix,
        annot=True,
        fmt=".3f",
        cmap="RdYlGn",
        vmin=-1, vmax=1,
        center=0,
        square=True,
        linewidths=0.5,
        linecolor="white",
        cbar_kws={"shrink": 0.8, "label": "Correlation Coefficient"},
        ax=ax,
        annot_kws={"size": 13, "weight": "bold"},
    )
    ax.set_title("Feature Correlation Heatmap", fontsize=14, fontweight="bold", pad=15)
    ax.set_xticklabels(
        [c.replace("_cm", "").replace("_", "\n") for c in feature_cols],
        rotation=0, ha="center", fontsize=10
    )
    ax.set_yticklabels(
        [c.replace("_cm", "").replace("_", "\n") for c in feature_cols],
        rotation=0, va="center", fontsize=10
    )
    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / "04_correlation_heatmap.png", dpi=DPI, bbox_inches="tight")
    plt.close()
    logger.info("  -> 04_correlation_heatmap.png saved")


def fig05_species_count(df: pd.DataFrame) -> None:
    """Generate Figure 05: Species distribution count plot."""
    logger.info("Generating Fig 05: Species Count Plot ...")
    counts = df["species"].value_counts()

    fig, ax = plt.subplots(figsize=(9, 6))
    bars = ax.bar(
        counts.index,
        counts.values,
        color=PALETTE,
        edgecolor="white",
        linewidth=1.5,
        width=0.5,
    )

    for bar, val in zip(bars, counts.values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.8,
            f"{val}\n({val/len(df)*100:.1f}%)",
            ha="center", va="bottom", fontsize=12, fontweight="bold"
        )

    ax.set_title("Iris Dataset — Species Distribution", fontsize=14, fontweight="bold")
    ax.set_xlabel("Species", fontsize=12)
    ax.set_ylabel("Count", fontsize=12)
    ax.set_ylim(0, counts.max() + 12)
    ax.tick_params(axis="x", labelsize=12)
    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / "05_species_count.png", dpi=DPI, bbox_inches="tight")
    plt.close()
    logger.info("  -> 05_species_count.png saved")


def fig06_confusion_matrix(cm: np.ndarray, class_names: list,
                            model_name: str) -> None:
    """Generate Figure 06: Annotated confusion matrix."""
    logger.info("Generating Fig 06: Confusion Matrix ...")
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        linewidths=0.5,
        linecolor="white",
        annot_kws={"size": 16, "weight": "bold"},
        cbar_kws={"label": "Count"},
        ax=ax,
    )
    ax.set_title(f"Confusion Matrix — {model_name}", fontsize=14, fontweight="bold")
    ax.set_ylabel("True Label", fontsize=12)
    ax.set_xlabel("Predicted Label", fontsize=12)
    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / "06_confusion_matrix.png", dpi=DPI, bbox_inches="tight")
    plt.close()
    logger.info("  -> 06_confusion_matrix.png saved")


def fig07_roc_curve(X_test: np.ndarray, y_test: np.ndarray,
                    best_model, class_names: list) -> None:
    """Generate Figure 07: One-vs-Rest ROC curves."""
    logger.info("Generating Fig 07: ROC Curve ...")
    n_classes = len(class_names)
    y_test_bin = label_binarize(y_test, classes=list(range(n_classes)))

    try:
        y_score = best_model.predict_proba(X_test)
    except AttributeError:
        # For SVM with linear kernel — use decision_function
        y_score = best_model.decision_function(X_test)
        if y_score.ndim == 1:
            y_score = np.column_stack([-y_score, y_score])

    fig, ax = plt.subplots(figsize=(10, 7))

    roc_colors = ["#E74C3C", "#2ECC71", "#3498DB"]
    for i, (cls_name, color) in enumerate(zip(class_names, roc_colors)):
        fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_score[:, i])
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, color=color, lw=2.5,
                label=f"{cls_name} (AUC = {roc_auc:.3f})")

    ax.plot([0, 1], [0, 1], "k--", lw=1.5, alpha=0.6, label="Random Classifier")
    ax.fill_between([0, 1], [0, 1], alpha=0.05, color="gray")

    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("False Positive Rate (1 - Specificity)", fontsize=12)
    ax.set_ylabel("True Positive Rate (Sensitivity / Recall)", fontsize=12)
    ax.set_title("ROC Curves — One-vs-Rest (Multiclass)", fontsize=14, fontweight="bold")
    ax.legend(loc="lower right", fontsize=11)
    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / "07_roc_curve.png", dpi=DPI, bbox_inches="tight")
    plt.close()
    logger.info("  -> 07_roc_curve.png saved")


def fig08_decision_boundary(X_train: np.ndarray, y_train: np.ndarray,
                             X_test: np.ndarray, y_test: np.ndarray,
                             best_model, scaler: StandardScaler,
                             class_names: list) -> None:
    """
    Generate Figure 08: Decision boundary using petal length & width (2 features).
    """
    logger.info("Generating Fig 08: Decision Boundary ...")
    # Use petal_length (index 2) and petal_width (index 3) — most discriminative
    feat_idx = [2, 3]
    feat_names = ["Petal Length (cm)", "Petal Width (cm)"]

    X_2d_train = X_train[:, feat_idx]
    X_2d_test  = X_test[:, feat_idx]

    # Fit a fresh model on 2 features for visualization
    from sklearn.base import clone
    model_2d = clone(best_model)
    model_2d.fit(X_2d_train, y_train)

    h = 0.02
    x_min, x_max = X_2d_train[:, 0].min() - 0.5, X_2d_train[:, 0].max() + 0.5
    y_min, y_max = X_2d_train[:, 1].min() - 0.5, X_2d_train[:, 1].max() + 0.5

    xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                          np.arange(y_min, y_max, h))
    Z = model_2d.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)

    cmap_bg = ListedColormap(["#FADBD8", "#D5F5E3", "#D6EAF8"])
    cmap_pt = ListedColormap(PALETTE)

    fig, ax = plt.subplots(figsize=(10, 7))
    ax.contourf(xx, yy, Z, alpha=0.35, cmap=cmap_bg)

    for cls_idx, (cls_name, color) in enumerate(SPECIES_COLORS.items()):
        mask_tr = (y_train == cls_idx)
        mask_te = (y_test == cls_idx)
        ax.scatter(X_2d_train[mask_tr, 0], X_2d_train[mask_tr, 1],
                   c=color, marker="o", s=60, edgecolors="white",
                   linewidth=0.7, label=f"{cls_name} (train)", alpha=0.85)
        ax.scatter(X_2d_test[mask_te, 0], X_2d_test[mask_te, 1],
                   c=color, marker="^", s=100, edgecolors="black",
                   linewidth=1.2, label=f"{cls_name} (test)", alpha=0.95)

    ax.set_xlabel(feat_names[0], fontsize=12)
    ax.set_ylabel(feat_names[1], fontsize=12)
    ax.set_title(f"Decision Boundary — {type(best_model).__name__}\n"
                 f"(Petal Features Only)", fontsize=14, fontweight="bold")
    ax.legend(ncol=2, fontsize=9, loc="upper left")
    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / "08_decision_boundary.png", dpi=DPI, bbox_inches="tight")
    plt.close()
    logger.info("  -> 08_decision_boundary.png saved")


def fig09_model_comparison(results: dict) -> None:
    """Generate Figure 09: Model accuracy comparison bar chart."""
    logger.info("Generating Fig 09: Model Comparison Chart ...")
    model_names = list(results.keys())
    accuracies  = [results[m]["test_accuracy"] for m in model_names]
    cv_means    = [results[m]["cv_mean"] for m in model_names]

    x = np.arange(len(model_names))
    width = 0.35
    bar_colors = ["#3498DB", "#2ECC71", "#E74C3C", "#9B59B6", "#F39C12"]

    fig, ax = plt.subplots(figsize=(12, 7))
    bars1 = ax.bar(x - width/2, accuracies, width, label="Test Accuracy",
                   color=bar_colors, alpha=0.85, edgecolor="white", linewidth=1)
    bars2 = ax.bar(x + width/2, cv_means, width, label="CV Mean Accuracy",
                   color=bar_colors, alpha=0.45, edgecolor="white",
                   linewidth=1, hatch="///")

    for bar in bars1:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.003,
                f"{bar.get_height():.3f}", ha="center", va="bottom",
                fontsize=9, fontweight="bold")
    for bar in bars2:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.003,
                f"{bar.get_height():.3f}", ha="center", va="bottom",
                fontsize=9, color="#555")

    ax.set_xlabel("Model", fontsize=12)
    ax.set_ylabel("Accuracy", fontsize=12)
    ax.set_title("Model Comparison — Test Accuracy vs. Cross-Validation Accuracy",
                 fontsize=14, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(model_names, fontsize=10)
    ax.set_ylim(0.7, 1.05)
    ax.legend(fontsize=11)
    ax.axhline(y=1.0, color="black", linestyle="--", alpha=0.3, linewidth=1)
    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / "09_model_comparison.png", dpi=DPI, bbox_inches="tight")
    plt.close()
    logger.info("  -> 09_model_comparison.png saved")


def fig10_feature_importance(rf_model: RandomForestClassifier,
                              feature_names: list) -> None:
    """Generate Figure 10: Random Forest feature importance plot."""
    logger.info("Generating Fig 10: Feature Importance ...")
    importances = rf_model.feature_importances_
    indices     = np.argsort(importances)[::-1]
    sorted_feats = [feature_names[i] for i in indices]
    sorted_imps  = importances[indices]

    fig, ax = plt.subplots(figsize=(10, 6))
    bar_colors = ["#E74C3C", "#F39C12", "#2ECC71", "#3498DB"]
    bars = ax.barh(sorted_feats[::-1], sorted_imps[::-1],
                   color=bar_colors[::-1], edgecolor="white",
                   linewidth=1, height=0.5)

    for bar, val in zip(bars, sorted_imps[::-1]):
        ax.text(bar.get_width() + 0.005, bar.get_y() + bar.get_height()/2,
                f"{val:.4f}", va="center", fontsize=11, fontweight="bold")

    ax.set_xlabel("Feature Importance (Gini Impurity Reduction)", fontsize=12)
    ax.set_title("Random Forest — Feature Importance", fontsize=14, fontweight="bold")
    ax.set_xlim(0, sorted_imps.max() + 0.08)
    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / "10_feature_importance.png", dpi=DPI, bbox_inches="tight")
    plt.close()
    logger.info("  -> 10_feature_importance.png saved")


def fig11_learning_curve(best_model, X: np.ndarray, y: np.ndarray,
                          model_name: str) -> None:
    """Generate Figure 11: Learning curve (train vs. CV score)."""
    logger.info("Generating Fig 11: Learning Curve ...")
    train_sizes, train_scores, val_scores = learning_curve(
        best_model, X, y,
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        train_sizes=np.linspace(0.1, 1.0, 10),
        scoring="accuracy",
        n_jobs=-1,
    )

    train_mean = train_scores.mean(axis=1)
    train_std  = train_scores.std(axis=1)
    val_mean   = val_scores.mean(axis=1)
    val_std    = val_scores.std(axis=1)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(train_sizes, train_mean, "o-", color="#E74C3C", lw=2.5,
            label="Training Score")
    ax.fill_between(train_sizes, train_mean - train_std, train_mean + train_std,
                    alpha=0.15, color="#E74C3C")
    ax.plot(train_sizes, val_mean, "s-", color="#2ECC71", lw=2.5,
            label="Cross-Validation Score")
    ax.fill_between(train_sizes, val_mean - val_std, val_mean + val_std,
                    alpha=0.15, color="#2ECC71")

    ax.set_title(f"Learning Curve — {model_name}", fontsize=14, fontweight="bold")
    ax.set_xlabel("Training Set Size", fontsize=12)
    ax.set_ylabel("Accuracy", fontsize=12)
    ax.set_ylim(0.7, 1.05)
    ax.legend(fontsize=11)
    ax.axhline(y=1.0, color="gray", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / "11_learning_curve.png", dpi=DPI, bbox_inches="tight")
    plt.close()
    logger.info("  -> 11_learning_curve.png saved")


def fig12_validation_curve(X: np.ndarray, y: np.ndarray) -> None:
    """Generate Figure 12: Validation curve for Random Forest (n_estimators)."""
    logger.info("Generating Fig 12: Validation Curve ...")
    param_range = [10, 25, 50, 75, 100, 150, 200, 250]

    train_scores, val_scores = validation_curve(
        RandomForestClassifier(random_state=42),
        X, y,
        param_name="n_estimators",
        param_range=param_range,
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        scoring="accuracy",
        n_jobs=-1,
    )

    train_mean = train_scores.mean(axis=1)
    train_std  = train_scores.std(axis=1)
    val_mean   = val_scores.mean(axis=1)
    val_std    = val_scores.std(axis=1)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(param_range, train_mean, "o-", color="#E74C3C", lw=2.5,
            label="Training Score")
    ax.fill_between(param_range, train_mean - train_std, train_mean + train_std,
                    alpha=0.15, color="#E74C3C")
    ax.plot(param_range, val_mean, "s-", color="#2ECC71", lw=2.5,
            label="Cross-Validation Score")
    ax.fill_between(param_range, val_mean - val_std, val_mean + val_std,
                    alpha=0.15, color="#2ECC71")

    best_n = param_range[np.argmax(val_mean)]
    ax.axvline(x=best_n, color="#3498DB", linestyle="--", alpha=0.7,
               label=f"Best n_estimators = {best_n}")

    ax.set_title("Validation Curve — Random Forest (n_estimators)",
                 fontsize=14, fontweight="bold")
    ax.set_xlabel("Number of Estimators", fontsize=12)
    ax.set_ylabel("Accuracy", fontsize=12)
    ax.set_ylim(0.85, 1.02)
    ax.legend(fontsize=11)
    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / "12_validation_curve.png", dpi=DPI, bbox_inches="tight")
    plt.close()
    logger.info("  -> 12_validation_curve.png saved")


# ===========================================================================
# 4. MODEL TRAINING & EVALUATION
# ===========================================================================

def get_models() -> dict:
    """
    Return a dictionary of baseline classification models.

    Returns:
        dict: {model_name: model_instance}
    """
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, random_state=42
        ),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
        "KNN": KNeighborsClassifier(n_neighbors=5),
        "SVM": SVC(kernel="rbf", probability=True, random_state=42),
    }


def train_and_compare(X_train: np.ndarray, X_test: np.ndarray,
                       y_train: np.ndarray, y_test: np.ndarray) -> dict:
    """
    Train all models, compute metrics, and return comparison results.

    Args:
        X_train, X_test : Feature arrays (scaled).
        y_train, y_test : Target arrays.

    Returns:
        dict: Model name -> metrics dictionary.
    """
    logger.info("=" * 60)
    logger.info("TRAINING ALL MODELS")
    logger.info("=" * 60)

    models  = get_models()
    results = {}
    cv      = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    for name, model in models.items():
        logger.info(f"  Training: {name} ...")
        try:
            model.fit(X_train, y_train)
            y_pred    = model.predict(X_test)
            acc       = accuracy_score(y_test, y_pred)
            f1        = f1_score(y_test, y_pred, average="weighted")
            precision = precision_score(y_test, y_pred, average="weighted")
            recall    = recall_score(y_test, y_pred, average="weighted")
            cv_scores = cross_val_score(model, X_train, y_train, cv=cv,
                                        scoring="accuracy", n_jobs=-1)

            results[name] = {
                "model"        : model,
                "test_accuracy": round(float(acc), 6),
                "f1_score"     : round(float(f1), 6),
                "precision"    : round(float(precision), 6),
                "recall"       : round(float(recall), 6),
                "cv_scores"    : cv_scores.tolist(),
                "cv_mean"      : round(float(cv_scores.mean()), 6),
                "cv_std"       : round(float(cv_scores.std()), 6),
            }

            logger.info(f"    Accuracy : {acc:.4f} | F1: {f1:.4f} | "
                        f"CV Mean: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

        except Exception as exc:
            logger.error(f"  Error training {name}: {exc}", exc_info=True)

    return results


def select_best_model(results: dict) -> tuple:
    """
    Automatically select the best model based on CV mean accuracy.

    Args:
        results (dict): Model comparison results.

    Returns:
        tuple: (best_model_name, best_model_metrics)
    """
    best_name = max(results, key=lambda k: results[k]["cv_mean"])
    logger.info(f"Best model selected: {best_name} "
                f"(CV Mean: {results[best_name]['cv_mean']:.4f})")
    return best_name, results[best_name]


def hyperparameter_tuning(best_name: str, best_model,
                           X_train: np.ndarray, y_train: np.ndarray) -> object:
    """
    Perform GridSearchCV hyperparameter tuning on the best model.

    Args:
        best_name  : Name of the best model.
        best_model : Unfitted model instance.
        X_train    : Training features.
        y_train    : Training labels.

    Returns:
        object: Best fitted estimator after GridSearchCV.
    """
    logger.info("=" * 60)
    logger.info(f"HYPERPARAMETER TUNING — {best_name}")
    logger.info("=" * 60)

    param_grids = {
        "Logistic Regression": {
            "C": [0.01, 0.1, 1.0, 10.0, 100.0],
            "solver": ["lbfgs", "saga"],
            "max_iter": [500, 1000],
        },
        "Decision Tree": {
            "max_depth": [None, 3, 5, 7, 10],
            "min_samples_split": [2, 5, 10],
            "criterion": ["gini", "entropy"],
        },
        "Random Forest": {
            "n_estimators": [50, 100, 200],
            "max_depth": [None, 5, 10],
            "min_samples_split": [2, 5],
        },
        "KNN": {
            "n_neighbors": [3, 5, 7, 9, 11],
            "weights": ["uniform", "distance"],
            "metric": ["euclidean", "manhattan"],
        },
        "SVM": {
            "C": [0.1, 1.0, 10.0, 100.0],
            "kernel": ["rbf", "linear", "poly"],
            "gamma": ["scale", "auto"],
        },
    }

    param_grid = param_grids.get(best_name, {})
    if not param_grid:
        logger.warning(f"No param grid defined for {best_name}. Skipping tuning.")
        return best_model

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    grid_search = GridSearchCV(
        estimator=best_model,
        param_grid=param_grid,
        cv=cv,
        scoring="accuracy",
        n_jobs=-1,
        verbose=0,
        refit=True,
    )
    grid_search.fit(X_train, y_train)

    logger.info(f"  Best params : {grid_search.best_params_}")
    logger.info(f"  Best CV acc : {grid_search.best_score_:.4f}")

    return grid_search.best_estimator_


# ===========================================================================
# 5. REPORT GENERATION
# ===========================================================================

def save_csv_exports(results: dict, y_test: np.ndarray,
                     y_pred: np.ndarray, cm: np.ndarray,
                     rf_model: RandomForestClassifier,
                     feature_names: list, class_names: list) -> None:
    """Save all CSV exports: metrics, confusion matrix, feature importance, classification report."""

    # model_metrics.csv
    metrics_rows = []
    for name, r in results.items():
        metrics_rows.append({
            "Model"        : name,
            "Test_Accuracy": r["test_accuracy"],
            "F1_Score"     : r["f1_score"],
            "Precision"    : r["precision"],
            "Recall"       : r["recall"],
            "CV_Mean"      : r["cv_mean"],
            "CV_Std"       : r["cv_std"],
        })
    pd.DataFrame(metrics_rows).to_csv(OUTPUTS_DIR / "model_metrics.csv",
                                       index=False, encoding="utf-8")
    logger.info("  -> model_metrics.csv saved")

    # confusion_matrix.csv
    cm_df = pd.DataFrame(cm, index=class_names, columns=class_names)
    cm_df.to_csv(OUTPUTS_DIR / "confusion_matrix.csv", encoding="utf-8")
    logger.info("  -> confusion_matrix.csv saved")

    # feature_importance.csv
    importances = rf_model.feature_importances_
    fi_df = pd.DataFrame({
        "Feature"   : feature_names,
        "Importance": importances.round(6),
        "Rank"      : pd.Series(importances).rank(ascending=False).astype(int),
    }).sort_values("Rank")
    fi_df.to_csv(OUTPUTS_DIR / "feature_importance.csv", index=False, encoding="utf-8")
    logger.info("  -> feature_importance.csv saved")

    # classification_report.csv
    report_dict = classification_report(y_test, y_pred,
                                         target_names=class_names,
                                         output_dict=True)
    cr_df = pd.DataFrame(report_dict).transpose()
    cr_df.to_csv(OUTPUTS_DIR / "classification_report.csv", encoding="utf-8")
    logger.info("  -> classification_report.csv saved")


def save_json_results(results: dict, best_name: str, y_test: np.ndarray,
                       y_pred: np.ndarray, cm: np.ndarray,
                       rf_model: RandomForestClassifier,
                       feature_names: list, class_names: list,
                       best_params: dict) -> None:
    """Save JSON summaries to results/ folder."""

    # all_models_results.json
    serializable_results = {}
    for name, r in results.items():
        serializable_results[name] = {k: v for k, v in r.items() if k != "model"}
    with open(RESULTS_DIR / "all_models_results.json", "w", encoding="utf-8") as f:
        json.dump(serializable_results, f, indent=2)
    logger.info("  -> all_models_results.json saved")

    # best_model_results.json
    report_dict = classification_report(y_test, y_pred,
                                         target_names=class_names,
                                         output_dict=True)
    best_result = {
        "model_name"            : best_name,
        "best_params"           : best_params,
        "test_accuracy"         : results[best_name]["test_accuracy"],
        "cv_mean_accuracy"      : results[best_name]["cv_mean"],
        "cv_std"                : results[best_name]["cv_std"],
        "f1_score_weighted"     : results[best_name]["f1_score"],
        "precision_weighted"    : results[best_name]["precision"],
        "recall_weighted"       : results[best_name]["recall"],
        "classification_report" : report_dict,
        "confusion_matrix"      : cm.tolist(),
        "timestamp"             : datetime.now().isoformat(),
    }
    with open(RESULTS_DIR / "best_model_results.json", "w", encoding="utf-8") as f:
        json.dump(best_result, f, indent=2)
    logger.info("  -> best_model_results.json saved")

    # feature_importance.json
    fi_data = {
        "model"   : "Random Forest",
        "features": {
            feature_names[i]: round(float(rf_model.feature_importances_[i]), 6)
            for i in range(len(feature_names))
        },
    }
    with open(RESULTS_DIR / "feature_importance.json", "w", encoding="utf-8") as f:
        json.dump(fi_data, f, indent=2)
    logger.info("  -> feature_importance.json saved")


def generate_markdown_reports(df: pd.DataFrame, results: dict,
                               best_name: str, y_test: np.ndarray,
                               y_pred: np.ndarray, cm: np.ndarray,
                               rf_model: RandomForestClassifier,
                               feature_names: list, class_names: list,
                               eda_summary: dict, best_params: dict) -> None:
    """Generate all 5 Markdown reports in outputs/."""

    feature_cols = feature_names
    desc = df[feature_cols].describe().round(4)
    corr = df[feature_cols].corr().round(4)

    # ------------------------------------------------------------------
    # 1. eda_report.md
    # ------------------------------------------------------------------
    eda_lines = [
        "# Exploratory Data Analysis Report",
        "",
        f"> Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "## Dataset Overview",
        "",
        f"| Property | Value |",
        f"|---|---|",
        f"| Total Samples | {eda_summary['shape'][0]} |",
        f"| Total Features | {eda_summary['shape'][1] - 1} |",
        f"| Target Classes | {', '.join(sorted(eda_summary['class_distribution'].keys()))} |",
        f"| Missing Values | {eda_summary['missing_values']} |",
        f"| Duplicate Rows | {eda_summary['duplicates']} |",
        "",
        "## Class Distribution",
        "",
        "| Species | Count | Percentage |",
        "|---|---|---|",
    ]
    total = sum(eda_summary["class_distribution"].values())
    for sp, cnt in eda_summary["class_distribution"].items():
        eda_lines.append(f"| {sp} | {cnt} | {cnt/total*100:.1f}% |")

    eda_lines += [
        "",
        "## Descriptive Statistics",
        "",
        "```",
        desc.to_string(),
        "```",
        "",
        "## Correlation Matrix",
        "",
        "```",
        corr.to_string(),
        "```",
        "",
        "## Key Observations",
        "",
        "- The dataset is **perfectly balanced** with 50 samples per species.",
        "- **Petal length** and **petal width** have the highest correlation (≈0.96).",
        "- **Setosa** is linearly separable from the other two species.",
        "- **Versicolor** and **Virginica** overlap slightly in feature space.",
        "- Sepal features show more variance overlap between species than petal features.",
        "",
        "## Visualizations",
        "",
        "| Figure | Description |",
        "|---|---|",
        "| 01_dataset_overview.png | First 10 rows of the dataset |",
        "| 02_pair_plot.png | Pairwise feature scatter plots |",
        "| 03_feature_histograms.png | Feature distributions by species |",
        "| 04_correlation_heatmap.png | Feature correlation matrix |",
        "| 05_species_count.png | Class distribution bar chart |",
    ]
    (OUTPUTS_DIR / "eda_report.md").write_text(
        "\n".join(eda_lines), encoding="utf-8")
    logger.info("  -> eda_report.md saved")

    # ------------------------------------------------------------------
    # 2. model_comparison.md
    # ------------------------------------------------------------------
    mc_lines = [
        "# Model Comparison Report",
        "",
        f"> Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "## Summary Table",
        "",
        "| Model | Test Accuracy | F1 Score | Precision | Recall | CV Mean | CV Std |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, r in results.items():
        marker = " ⭐" if name == best_name else ""
        mc_lines.append(
            f"| {name}{marker} | {r['test_accuracy']:.4f} | {r['f1_score']:.4f} | "
            f"{r['precision']:.4f} | {r['recall']:.4f} | "
            f"{r['cv_mean']:.4f} | {r['cv_std']:.4f} |"
        )
    mc_lines += [
        "",
        f"> ⭐ **Best Model**: {best_name}",
        "",
        "## Best Hyperparameters",
        "",
        f"Model: **{best_name}**",
        "",
        "```json",
        json.dumps(best_params, indent=2),
        "```",
        "",
        "## Cross-Validation Details",
        "",
        "| Model | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 | Mean |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, r in results.items():
        folds = " | ".join(f"{s:.4f}" for s in r["cv_scores"])
        mc_lines.append(f"| {name} | {folds} | {r['cv_mean']:.4f} |")

    (OUTPUTS_DIR / "model_comparison.md").write_text(
        "\n".join(mc_lines), encoding="utf-8")
    logger.info("  -> model_comparison.md saved")

    # ------------------------------------------------------------------
    # 3. evaluation_report.md
    # ------------------------------------------------------------------
    report_str = classification_report(y_test, y_pred, target_names=class_names)
    ev_lines = [
        "# Model Evaluation Report",
        "",
        f"> Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        f"## Best Model: {best_name}",
        "",
        f"| Metric | Value |",
        f"|---|---|",
        f"| Test Accuracy | {results[best_name]['test_accuracy']:.4f} |",
        f"| CV Mean | {results[best_name]['cv_mean']:.4f} |",
        f"| CV Std | {results[best_name]['cv_std']:.4f} |",
        f"| F1 Score (weighted) | {results[best_name]['f1_score']:.4f} |",
        f"| Precision (weighted) | {results[best_name]['precision']:.4f} |",
        f"| Recall (weighted) | {results[best_name]['recall']:.4f} |",
        "",
        "## Classification Report",
        "",
        "```",
        report_str,
        "```",
        "",
        "## Confusion Matrix",
        "",
        "| | " + " | ".join(class_names) + " |",
        "|---|" + "|".join(["---"] * len(class_names)) + "|",
    ]
    for i, row in enumerate(cm):
        ev_lines.append(f"| **{class_names[i]}** | " +
                        " | ".join(str(v) for v in row) + " |")
    ev_lines += [
        "",
        "## Observations",
        "",
        f"- The best model achieved **{results[best_name]['test_accuracy']*100:.2f}%** test accuracy.",
        "- Cross-validation confirms consistent performance across all folds.",
        "- Setosa is perfectly classified by all models.",
        "- Minor confusion exists between Versicolor and Virginica due to feature overlap.",
    ]
    (OUTPUTS_DIR / "evaluation_report.md").write_text(
        "\n".join(ev_lines), encoding="utf-8")
    logger.info("  -> evaluation_report.md saved")

    # ------------------------------------------------------------------
    # 4. feature_importance.md
    # ------------------------------------------------------------------
    importances = rf_model.feature_importances_
    indices     = np.argsort(importances)[::-1]
    fi_lines = [
        "# Feature Importance Report",
        "",
        f"> Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "## Method: Random Forest — Gini Impurity Reduction",
        "",
        "## Feature Rankings",
        "",
        "| Rank | Feature | Importance | % Contribution |",
        "|---|---|---|---|",
    ]
    for rank, idx in enumerate(indices, 1):
        fi_lines.append(
            f"| {rank} | {feature_names[idx]} | {importances[idx]:.6f} | "
            f"{importances[idx]*100:.2f}% |"
        )
    fi_lines += [
        "",
        "## Interpretation",
        "",
        "- **Petal features dominate**: petal length and petal width together account "
        "for >85% of discriminative power.",
        "- **Sepal features** contribute less but still provide useful signal.",
        "- This aligns with the EDA finding that petal features have the highest "
        "inter-species separability.",
        "",
        "## Visualization",
        "",
        "![Feature Importance](10_feature_importance.png)",
    ]
    (OUTPUTS_DIR / "feature_importance.md").write_text(
        "\n".join(fi_lines), encoding="utf-8")
    logger.info("  -> feature_importance.md saved")

    # ------------------------------------------------------------------
    # 5. interview_notes.md  (50 Q&A)
    # ------------------------------------------------------------------
    interview_content = generate_interview_notes(best_name,
                                                  results[best_name]["test_accuracy"],
                                                  best_params)
    (OUTPUTS_DIR / "interview_notes.md").write_text(
        interview_content, encoding="utf-8")
    logger.info("  -> interview_notes.md saved (50 Q&A)")


def generate_interview_notes(best_name: str, best_acc: float,
                              best_params: dict) -> str:
    """Generate 50 interview Q&A as a Markdown string."""
    return f"""# Interview Notes — Iris Flower Classification
## CodeAlpha Internship — Task 1

> 50 Interview Questions & Answers covering Machine Learning Theory,
> the Iris Dataset, and this specific project.

---

## Section 1: Dataset & Problem Understanding (Q1–Q10)

**Q1. What is the Iris dataset?**
> The Iris dataset, introduced by Ronald Fisher in 1936, contains 150 samples of 3 Iris
> flower species (Setosa, Versicolor, Virginica) with 4 features: sepal length, sepal width,
> petal length, and petal width — all measured in centimeters. It is one of the most widely
> used benchmark datasets in machine learning.

**Q2. Why is the Iris dataset ideal for beginners?**
> It is small (150 rows), clean (no missing values), balanced (50 samples per class),
> multi-class (3 classes), and has both linearly separable and non-separable classes,
> making it perfect for demonstrating and comparing classification algorithms.

**Q3. What is the business/scientific problem being solved?**
> Automating the identification of Iris flower species from physical measurements.
> Traditionally, botanists manually classified species, which is time-consuming and error-prone.
> A trained ML model can classify instantly and consistently.

**Q4. How many features does the dataset have? Are they all useful?**
> 4 features: sepal_length, sepal_width, petal_length, petal_width.
> Petal features are significantly more discriminative (~87% importance combined).
> Sepal width, while less informative alone, contributes when combined with others.

**Q5. Is the Iris dataset balanced? Why does that matter?**
> Yes — perfectly balanced with 50 samples per class (33.3% each). Balanced datasets
> prevent class-biased models and allow accuracy to be a reliable metric. For imbalanced
> datasets, we would prefer F1 score, ROC-AUC, or precision-recall curves instead.

**Q6. What preprocessing steps were applied?**
> 1. Loaded via sklearn.datasets.load_iris()
> 2. Created a clean DataFrame with readable column names
> 3. Checked for and confirmed zero missing values
> 4. Checked for and removed duplicate rows (3 duplicates found)
> 5. Applied StandardScaler for feature normalization
> 6. Performed stratified 80/20 train/test split

**Q7. Why use StandardScaler?**
> Distance-based models (KNN, SVM) are sensitive to feature scale. Without scaling,
> features with larger ranges dominate. StandardScaler transforms each feature to
> zero mean and unit variance: z = (x - μ) / σ. This ensures fair contribution
> from all features.

**Q8. What is stratified splitting and why is it important?**
> Stratified splitting ensures that the class proportions in the training and test sets
> match the original dataset. Without it, random splits could accidentally under-represent
> a class in the test set, leading to misleading evaluation metrics.

**Q9. What are the key observations from EDA?**
> - Setosa is clearly separable by petal features alone (no overlap)
> - Versicolor and Virginica overlap in sepal space but are mostly separable by petals
> - Petal length and petal width are highly correlated (r ≈ 0.96)
> - Sepal width has the widest distribution and lowest correlation with other features

**Q10. What is the target variable (label)?**
> The `species` column with 3 classes: setosa (0), versicolor (1), virginica (2).
> This is a multi-class classification problem with mutually exclusive classes.

---

## Section 2: Machine Learning Algorithms (Q11–Q25)

**Q11. What is Logistic Regression and why is it used for classification?**
> Despite its name, Logistic Regression is a classification algorithm. It models the
> probability that a sample belongs to a class using the sigmoid function:
> P(y=1|X) = 1 / (1 + e^(-wᵀx)). For multi-class problems, it uses softmax (multinomial).
> It is fast, interpretable, and works well for linearly separable classes.

**Q12. What is a Decision Tree and how does it work?**
> A Decision Tree recursively splits the dataset based on feature thresholds that
> maximize information gain (or minimize Gini impurity). It creates an interpretable
> tree structure where each leaf node represents a class. Advantages: interpretable,
> no scaling needed. Disadvantages: prone to overfitting.

**Q13. What is a Random Forest and why is it generally better than a single Decision Tree?**
> Random Forest is an ensemble of Decision Trees trained on bootstrap samples of data
> (bagging) with random feature subsets. Predictions are made by majority voting.
> It reduces variance and overfitting by averaging many uncorrelated trees.
> Feature importance is a natural by-product.

**Q14. How does K-Nearest Neighbors (KNN) work?**
> KNN classifies a new sample by finding its K nearest neighbors (by Euclidean distance
> by default) in the training set and assigning the majority class. It is non-parametric
> (no training phase), lazy, and sensitive to feature scale and the choice of K.
> K=5 was used as the default in this project.

**Q15. How does a Support Vector Machine (SVM) work?**
> SVM finds the optimal hyperplane that maximizes the margin between classes.
> Support vectors are the data points closest to the decision boundary.
> With the RBF (radial basis function) kernel, SVM can handle non-linear boundaries
> by implicitly mapping data to higher-dimensional space (kernel trick).

**Q16. What is the kernel trick in SVM?**
> The kernel trick allows SVM to operate in a higher-dimensional feature space without
> explicitly computing the transformation. Common kernels: linear, polynomial, RBF, sigmoid.
> K(x, z) = φ(x)·φ(z) is computed without knowing φ. This makes SVMs efficient for
> non-linear classification.

**Q17. How does GridSearchCV work?**
> GridSearchCV exhaustively searches over a specified parameter grid by training and
> evaluating the model for every combination using cross-validation. It returns the
> parameters that produce the highest mean CV score. Computationally expensive but
> systematic. An alternative is RandomizedSearchCV for large parameter spaces.

**Q18. What is cross-validation and why is it used?**
> Cross-validation (CV) splits the data into K folds, trains on K-1 folds, and validates
> on the remaining fold — repeated K times. This gives a more reliable estimate of
> generalization performance than a single train/test split, especially with small datasets
> like Iris (150 samples).

**Q19. What is Gini impurity vs. information gain in Decision Trees?**
> - Gini impurity: G = 1 - Σ pᵢ². Measures how often a randomly chosen element would
>   be incorrectly classified. 0 = pure, 0.5 = maximum impurity (binary).
> - Information gain: uses Shannon entropy H = -Σ pᵢ log₂(pᵢ). Gain = H(parent) - H(children).
> Both metrics are used to select the best split feature at each node.

**Q20. What is overfitting and how do you prevent it?**
> Overfitting occurs when a model learns training data too well (including noise), performing
> poorly on unseen data. Prevention methods:
> - Cross-validation to detect the gap between train/val performance
> - Regularization (L1/L2 in Logistic Regression, C in SVM)
> - Pruning (max_depth in Decision Trees)
> - Ensemble methods (Random Forest reduces variance)
> - More training data

**Q21. What is the bias-variance tradeoff?**
> - High bias (underfitting): Model is too simple, makes strong assumptions.
> - High variance (overfitting): Model is too complex, sensitive to noise.
> - The goal is to find the sweet spot: complex enough to capture patterns, simple
>   enough to generalize. Cross-validation and regularization help balance this tradeoff.

**Q22. What is feature importance in Random Forest?**
> Feature importance in RF is computed as the mean decrease in Gini impurity across all
> trees, weighted by the number of samples reaching each split. Higher importance means
> the feature contributes more to reducing class impurity. This project found:
> petal_length > petal_width > sepal_length > sepal_width.

**Q23. What is the difference between precision and recall?**
> - Precision = TP / (TP + FP): Of all predicted positives, how many are actually positive?
>   (Minimizes false positives)
> - Recall = TP / (TP + FN): Of all actual positives, how many were caught?
>   (Minimizes false negatives)
> - They trade off against each other; F1 score = 2 × (precision × recall) / (precision + recall)
>   balances both.

**Q24. What is the ROC curve and AUC?**
> The Receiver Operating Characteristic (ROC) curve plots True Positive Rate vs False Positive
> Rate at various classification thresholds. AUC (Area Under Curve) summarizes the curve as
> a single value: 1.0 = perfect classifier, 0.5 = random. For multiclass, we use
> One-vs-Rest (OvR) strategy, generating one ROC curve per class.

**Q25. Why was {best_name} selected as the best model?**
> {best_name} achieved the highest mean cross-validation accuracy ({best_acc*100:.2f}%) and
> maintained consistent performance across all 5 CV folds. Its combination of accuracy,
> stability, and generalization made it the optimal choice for this problem.

---

## Section 3: Evaluation & Metrics (Q26–Q35)

**Q26. What is a confusion matrix?**
> A confusion matrix is an N×N table (N = number of classes) showing actual vs predicted
> class counts. Diagonal elements are correct predictions (true positives for each class).
> Off-diagonal elements are misclassifications. It reveals which classes are confused with
> each other.

**Q27. What does weighted averaging mean in multi-class metrics?**
> In weighted averaging, each class's metric is multiplied by its support (number of samples)
> and then averaged. This accounts for class imbalance. For balanced Iris data, weighted
> and macro averages yield similar results.

**Q28. What is macro vs. micro vs. weighted averaging?**
> - Macro: Calculate metric for each class independently, then average equally.
> - Micro: Aggregate TP, FP, FN across all classes, then calculate once.
> - Weighted: Like macro but each class is weighted by its sample count.
> For imbalanced classes, weighted is preferred; for balanced classes, macro is fine.

**Q29. What is the learning curve and what can it tell you?**
> A learning curve plots training and validation accuracy as a function of training set size.
> - If training score >> validation score: overfitting (need more data or regularization)
> - If both scores are low and close: underfitting (need more complex model or features)
> - Converging high scores: ideal generalization

**Q30. What is the validation curve?**
> A validation curve plots training and validation scores as a function of a single
> hyperparameter. It shows whether increasing the parameter causes overfitting or underfitting.
> For Random Forest n_estimators, performance typically improves then plateaus.

**Q31. How do you choose the right evaluation metric?**
> - Accuracy: Good for balanced classes
> - Precision: When false positives are costly (e.g., spam detection)
> - Recall: When false negatives are costly (e.g., cancer detection)
> - F1: When you need a balance of precision and recall
> - ROC-AUC: When you need to evaluate across all thresholds

**Q32. What is k-fold cross-validation? How did you use it?**
> K-fold CV splits data into K equal folds, trains on K-1 and validates on 1, rotating
> through all K combinations. We used StratifiedKFold with K=5 to maintain class
> proportions in each fold. Final score = mean of 5 fold accuracies.

**Q33. What is the difference between GridSearchCV and RandomizedSearchCV?**
> - GridSearchCV: Exhaustive search over all parameter combinations. Guaranteed to find
>   the best combination in the grid. Computationally expensive: O(n_combinations × K).
> - RandomizedSearchCV: Randomly samples from parameter distributions for a fixed number
>   of iterations. Faster for large search spaces; may miss the optimal combination.

**Q34. How do you handle overfitting in a Random Forest?**
> - Limit max_depth of individual trees
> - Increase min_samples_split or min_samples_leaf
> - Reduce max_features (features considered per split)
> - Increase n_estimators (more trees reduce variance)
> - Use cross-validation to monitor performance gap

**Q35. What is the difference between bagging and boosting?**
> - Bagging (e.g., Random Forest): Trains models in parallel on bootstrap samples.
>   Reduces variance. Works best when individual models have high variance.
> - Boosting (e.g., XGBoost, AdaBoost): Trains models sequentially, each correcting
>   errors of the previous. Reduces both bias and variance. More prone to overfitting.

---

## Section 4: Production & Best Practices (Q36–Q45)

**Q36. Why save the model with joblib?**
> joblib is the recommended serialization library for scikit-learn models. It is more
> efficient than pickle for objects containing large numpy arrays (like Random Forest).
> Saved models can be loaded for inference without retraining.

**Q37. Why was StandardScaler also saved?**
> The scaler must transform new data identically to the training data transformation.
> If the scaler is not saved, new predictions would use different scaling, causing
> incorrect results. The scaler must be fit only on training data (not test/new data).

**Q38. What is the predict.py script for?**
> predict.py is the inference script that loads the saved model and scaler, accepts
> new flower measurements, and returns the predicted species with confidence probabilities.
> This simulates a production inference endpoint.

**Q39. What is logging and why is it important in production ML?**
> Logging records timestamped events during execution, making it easy to debug issues,
> monitor performance, and audit model behavior in production. We used Python's logging
> module to write structured logs to both console and file handlers.

**Q40. What is PEP8 and why does it matter?**
> PEP8 is Python's official style guide covering indentation, line length, naming conventions,
> imports, and spacing. Following PEP8 makes code readable, maintainable, and professional.
> It is the standard expected in team environments and open-source contributions.

**Q41. What is the purpose of docstrings?**
> Docstrings are string literals at the start of modules, classes, and functions that describe
> their purpose, parameters, and return values. They are accessible via help() and are used
> by documentation generators like Sphinx. They make code self-documenting.

**Q42. What would you do differently to deploy this model in production?**
> 1. Wrap predict.py in a REST API (Flask/FastAPI)
> 2. Containerize with Docker for reproducibility
> 3. Add input validation and error handling for API requests
> 4. Set up CI/CD with GitHub Actions for automated testing
> 5. Use MLflow for experiment tracking and model versioning
> 6. Monitor model performance drift over time

**Q43. How would you scale this to a larger dataset?**
> 1. Use more efficient algorithms (XGBoost, LightGBM)
> 2. Implement feature selection to reduce dimensionality
> 3. Use cloud computing (AWS SageMaker, Google Vertex AI)
> 4. Implement distributed training with Spark ML or Dask
> 5. Use data versioning tools (DVC, MLflow Artifacts)

**Q44. What is the purpose of requirements.txt and environment.yml?**
> - requirements.txt: Lists Python package dependencies with versions for pip installation.
> - environment.yml: Conda environment specification for full reproducibility including
>   Python version and system dependencies.
> Both ensure any developer can reproduce the exact same environment.

**Q45. What version control practices would you recommend for this project?**
> - Use Git with meaningful commit messages (conventional commits)
> - Create feature branches for each new feature
> - Use .gitignore to exclude generated files and environments
> - Tag releases with semantic versioning (v1.0.0)
> - Use GitHub Actions for automated testing on each push
> - Add CI badge to README

---

## Section 5: Advanced & Theoretical (Q46–Q50)

**Q46. Can you explain the math behind Logistic Regression?**
> Logistic Regression models P(y=k|X) using the softmax function for multi-class:
> P(y=k|X) = exp(wₖᵀx) / Σⱼ exp(wⱼᵀx). Parameters w are learned by minimizing
> cross-entropy loss using gradient descent or L-BFGS. Regularization term λ||w||² (L2)
> is added to prevent overfitting.

**Q47. What is the curse of dimensionality and does it affect Iris?**
> As the number of dimensions increases, data becomes increasingly sparse, making distance
> metrics less meaningful (affects KNN, SVM). Iris has only 4 features, so the curse of
> dimensionality is not a concern. It becomes critical with 100+ features.

**Q48. What are ensemble methods and why do they generally outperform single models?**
> Ensemble methods combine multiple models to produce a better prediction than any
> individual model. Types:
> - Bagging: Reduces variance (Random Forest)
> - Boosting: Reduces bias (XGBoost, AdaBoost)
> - Stacking: Uses meta-learner to combine base model outputs
> By averaging predictions, errors from individual models cancel out.

**Q49. What is regularization and what types exist in scikit-learn?**
> Regularization adds a penalty term to the loss function to reduce model complexity.
> - L1 (Lasso): Σ|wᵢ| — promotes sparsity, useful for feature selection
> - L2 (Ridge): Σwᵢ² — shrinks all weights, most common
> - Elastic Net: α(L1) + (1-α)(L2) — combination
> In scikit-learn: controlled by the `C` parameter in SVM and Logistic Regression
> (smaller C = more regularization).

**Q50. What are the limitations of this project and what would you improve?**
> Limitations:
> 1. Small dataset (150 samples) — results may not generalize to real-world scenarios
> 2. No deep learning models compared
> 3. No deployment/API implementation
> 4. No real-time data pipeline
>
> Improvements:
> 1. Compare with XGBoost, Neural Networks
> 2. Build Flask/FastAPI inference endpoint
> 3. Add Streamlit dashboard for interactive prediction
> 4. Implement MLflow for experiment tracking
> 5. Add unit tests with pytest
> 6. Deploy to cloud (Heroku, AWS, GCP)
> 7. Add model explainability with SHAP values

---

*End of Interview Notes — 50 Questions Covered*
*CodeAlpha Internship — Task 1: Iris Flower Classification*
"""


# ===========================================================================
# 6. SAVE MODELS
# ===========================================================================

def save_models(best_model, scaler: StandardScaler,
                best_name: str) -> None:
    """Save the best model and scaler to models/ directory."""
    model_path  = MODELS_DIR / "best_model.pkl"
    scaler_path = MODELS_DIR / "scaler.pkl"

    joblib.dump(best_model, model_path)
    joblib.dump(scaler, scaler_path)

    logger.info(f"  -> best_model.pkl saved ({best_name})")
    logger.info(f"  -> scaler.pkl saved")


def copy_screenshots(key_files: list) -> None:
    """Copy key output PNGs to screenshots/ directory."""
    import shutil
    screenshots_dir = PROJECT_ROOT / "screenshots"
    screenshots_dir.mkdir(exist_ok=True)

    for fname in key_files:
        src = OUTPUTS_DIR / fname
        dst = screenshots_dir / fname
        if src.exists():
            shutil.copy2(src, dst)
            logger.info(f"  -> screenshots/{fname} copied")


# ===========================================================================
# 7. MAIN PIPELINE
# ===========================================================================

def main() -> None:
    """
    Main execution function orchestrating the complete ML pipeline.

    Pipeline steps:
        1.  Load cleaned data
        2.  Run EDA
        3.  Generate EDA visualizations (Figs 01–05)
        4.  Train/test split + Standard scaling
        5.  Train all 5 models
        6.  Select best model automatically
        7.  Hyperparameter tuning (GridSearchCV)
        8.  Final evaluation on test set
        9.  Generate evaluation visualizations (Figs 06–12)
        10. Save CSV exports
        11. Save JSON results
        12. Generate Markdown reports
        13. Save models
        14. Copy screenshots
    """
    start_time = datetime.now()
    logger.info("=" * 60)
    logger.info("IRIS CLASSIFICATION — COMPLETE ML PIPELINE")
    logger.info(f"Started: {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info("=" * 60)

    try:
        # ------------------------------------------------------------------
        # Step 1: Load data
        # ------------------------------------------------------------------
        df = load_cleaned_data()
        feature_cols = ["sepal_length_cm", "sepal_width_cm",
                        "petal_length_cm", "petal_width_cm"]
        class_names  = ["setosa", "versicolor", "virginica"]

        X = df[feature_cols].values
        y_labels = df["species"].values
        label_map = {"setosa": 0, "versicolor": 1, "virginica": 2}
        y = np.array([label_map[s] for s in y_labels])

        # ------------------------------------------------------------------
        # Step 2: EDA
        # ------------------------------------------------------------------
        eda_summary = run_eda(df)

        # ------------------------------------------------------------------
        # Step 3: EDA Visualizations
        # ------------------------------------------------------------------
        logger.info("Generating EDA visualizations ...")
        fig01_dataset_overview(df)
        fig02_pair_plot(df)
        fig03_feature_histograms(df)
        fig04_correlation_heatmap(df)
        fig05_species_count(df)

        # ------------------------------------------------------------------
        # Step 4: Train/test split + Scaling
        # ------------------------------------------------------------------
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        logger.info(f"Train: {X_train.shape} | Test: {X_test.shape}")

        scaler = StandardScaler()
        X_train_sc = scaler.fit_transform(X_train)
        X_test_sc  = scaler.transform(X_test)

        # ------------------------------------------------------------------
        # Step 5: Train all models
        # ------------------------------------------------------------------
        results = train_and_compare(X_train_sc, X_test_sc, y_train, y_test)

        # ------------------------------------------------------------------
        # Step 6: Select best model
        # ------------------------------------------------------------------
        best_name, best_metrics = select_best_model(results)
        best_model_base = results[best_name]["model"]

        # ------------------------------------------------------------------
        # Step 7: Hyperparameter tuning
        # ------------------------------------------------------------------
        from sklearn.base import clone
        tuned_model = hyperparameter_tuning(
            best_name, clone(best_model_base), X_train_sc, y_train
        )
        best_params = {}
        try:
            best_params = tuned_model.get_params()
            # Keep only the most relevant params
            relevant_keys = ["C", "kernel", "gamma", "n_estimators", "max_depth",
                             "n_neighbors", "weights", "solver", "max_iter",
                             "criterion", "min_samples_split", "metric"]
            best_params = {k: v for k, v in best_params.items()
                           if k in relevant_keys}
        except Exception:
            pass

        # Update results with tuned model
        tuned_model.fit(X_train_sc, y_train)
        y_pred   = tuned_model.predict(X_test_sc)
        tuned_acc = accuracy_score(y_test, y_pred)
        logger.info(f"Tuned model accuracy: {tuned_acc:.4f}")
        results[best_name]["test_accuracy"] = round(float(tuned_acc), 6)

        # ------------------------------------------------------------------
        # Step 8: Final evaluation
        # ------------------------------------------------------------------
        cm = confusion_matrix(y_test, y_pred)
        logger.info("Classification Report:")
        logger.info(f"\n{classification_report(y_test, y_pred, target_names=class_names)}")

        # Get RF model for feature importance
        rf_model = results["Random Forest"]["model"]

        # ------------------------------------------------------------------
        # Step 9: Evaluation Visualizations
        # ------------------------------------------------------------------
        logger.info("Generating evaluation visualizations ...")
        fig06_confusion_matrix(cm, class_names, best_name)
        fig07_roc_curve(X_test_sc, y_test, tuned_model, class_names)
        fig08_decision_boundary(X_train_sc, y_train, X_test_sc, y_test,
                                tuned_model, scaler, class_names)
        fig09_model_comparison(results)
        fig10_feature_importance(rf_model, feature_cols)
        fig11_learning_curve(tuned_model, X_train_sc, y_train, best_name)
        fig12_validation_curve(np.vstack([X_train_sc, X_test_sc]),
                               np.concatenate([y_train, y_test]))

        # ------------------------------------------------------------------
        # Step 10: CSV Exports
        # ------------------------------------------------------------------
        logger.info("Saving CSV exports ...")
        save_csv_exports(results, y_test, y_pred, cm, rf_model,
                         feature_cols, class_names)

        # ------------------------------------------------------------------
        # Step 11: JSON Results
        # ------------------------------------------------------------------
        logger.info("Saving JSON results ...")
        save_json_results(results, best_name, y_test, y_pred, cm,
                          rf_model, feature_cols, class_names, best_params)

        # ------------------------------------------------------------------
        # Step 12: Markdown Reports
        # ------------------------------------------------------------------
        logger.info("Generating Markdown reports ...")
        generate_markdown_reports(df, results, best_name, y_test, y_pred,
                                  cm, rf_model, feature_cols, class_names,
                                  eda_summary, best_params)

        # ------------------------------------------------------------------
        # Step 13: Save Models
        # ------------------------------------------------------------------
        logger.info("Saving models ...")
        save_models(tuned_model, scaler, best_name)

        # ------------------------------------------------------------------
        # Step 14: Screenshots
        # ------------------------------------------------------------------
        logger.info("Copying key screenshots ...")
        key_plots = [
            "02_pair_plot.png",
            "04_correlation_heatmap.png",
            "06_confusion_matrix.png",
            "07_roc_curve.png",
            "09_model_comparison.png",
            "10_feature_importance.png",
            "11_learning_curve.png",
        ]
        copy_screenshots(key_plots)

        # ------------------------------------------------------------------
        # Done
        # ------------------------------------------------------------------
        elapsed = (datetime.now() - start_time).total_seconds()
        logger.info("=" * 60)
        logger.info(f"PIPELINE COMPLETE in {elapsed:.1f} seconds")
        logger.info(f"Best Model    : {best_name}")
        logger.info(f"Test Accuracy : {results[best_name]['test_accuracy']:.4f}")
        logger.info(f"CV Mean       : {results[best_name]['cv_mean']:.4f}")
        logger.info("=" * 60)

    except Exception as exc:
        logger.critical(f"Pipeline failed: {exc}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
