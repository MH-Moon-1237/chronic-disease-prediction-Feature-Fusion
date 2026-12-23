"""Held-out evaluation for the primary chronic-disease experiment (Figures 5-6).

Reports accuracy, positive-class precision/sensitivity/F1, specificity and
ROC-AUC for Decision Tree, Random Forest, XGBoost and the proposed soft-voting
ensemble. Saves numerical confusion matrices and held-out predictions.

Run main.py first, or run this file directly to train if no bundle exists:
    python evaluation.py --data chronic_disease_prediction_dataset.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, auc, classification_report, confusion_matrix,
    f1_score, precision_score, recall_score, roc_curve,
)

from main import DEFAULT_BUNDLE_PATH, DEFAULT_DATA_PATH, load_or_train_bundle

RESULTS_DIR = Path("results")
FIGURES_DIR = RESULTS_DIR / "figures"
MODEL_ORDER = ["Decision Tree", "Random Forest", "XGBoost", "Proposed Model"]


def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> dict[str, float]:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    fpr, tpr, _ = roc_curve(y_true, y_prob, pos_label=1)
    return {
        "Accuracy (%)": accuracy_score(y_true, y_pred) * 100.0,
        "Precision": precision_score(y_true, y_pred, pos_label=1, zero_division=0),
        "Sensitivity": recall_score(y_true, y_pred, pos_label=1, zero_division=0),
        "Specificity": tn / (tn + fp) if (tn + fp) else 0.0,
        "F1-score": f1_score(y_true, y_pred, pos_label=1, zero_division=0),
        "AUC-ROC": auc(fpr, tpr),
    }


def run_evaluation(bundle: dict) -> pd.DataFrame:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    y_true = np.asarray(bundle["y_test"], dtype=int)
    models = bundle["models"]
    model_names = [name for name in MODEL_ORDER if name in models]
    missing = set(MODEL_ORDER) - set(model_names)
    if missing:
        raise KeyError(f"Saved bundle is missing manuscript classifiers: {sorted(missing)}")

    rows, prediction_frame = [], pd.DataFrame({"y_true": y_true})
    fig_cm, axes_cm = plt.subplots(2, 2, figsize=(10, 9))
    axes_cm = axes_cm.ravel()
    fig_roc, ax_roc = plt.subplots(figsize=(7, 6))

    for index, name in enumerate(model_names):
        y_pred = np.asarray(bundle["predictions"][name], dtype=int)
        y_prob = np.asarray(bundle["probabilities"][name], dtype=float)
        if len(y_pred) != len(y_true) or len(y_prob) != len(y_true):
            raise ValueError(f"Prediction length mismatch for {name}.")
        metrics = calculate_metrics(y_true, y_pred, y_prob)
        rows.append({"Model": name, **metrics})
        prediction_frame[f"{name}_pred"] = y_pred
        prediction_frame[f"{name}_prob_yes"] = y_prob

        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        pd.DataFrame(cm, index=["Actual No", "Actual Yes"],
                     columns=["Predicted No", "Predicted Yes"]).to_csv(
            RESULTS_DIR / f"confusion_matrix_{index + 1}.csv", index=True
        )
        ax = axes_cm[index]
        ax.imshow(cm, cmap="Blues")
        ax.set_title(name)
        ax.set_xlabel("Predicted label")
        ax.set_ylabel("True label")
        ax.set_xticks([0, 1], labels=["No", "Yes"])
        ax.set_yticks([0, 1], labels=["No", "Yes"])
        for (row_idx, col_idx), value in np.ndenumerate(cm):
            ax.text(col_idx, row_idx, str(int(value)), ha="center", va="center", fontsize=12)

        fpr, tpr, _ = roc_curve(y_true, y_prob, pos_label=1)
        ax_roc.plot(fpr, tpr, label=f"{name} (AUC={metrics['AUC-ROC']:.4f})")
        print(f"\n--- {name} ---")
        print(classification_report(y_true, y_pred, labels=[0, 1],
                                    target_names=["No Disease", "Yes Disease"],
                                    digits=4, zero_division=0))
        print("Confusion matrix [[TN, FP], [FN, TP]]:")
        print(cm)

    fig_cm.tight_layout()
    fig_cm.savefig(FIGURES_DIR / "Fig5_confusion_matrices.png", dpi=600, bbox_inches="tight")
    plt.close(fig_cm)

    ax_roc.plot([0, 1], [0, 1], linestyle="--", linewidth=1, label="Chance")
    ax_roc.set_xlabel("False Positive Rate")
    ax_roc.set_ylabel("True Positive Rate")
    ax_roc.set_title("ROC curves")
    ax_roc.legend(loc="lower right")
    ax_roc.grid(alpha=0.25)
    fig_roc.tight_layout()
    fig_roc.savefig(FIGURES_DIR / "Fig6_ROC_curves.png", dpi=600, bbox_inches="tight")
    plt.close(fig_roc)

    results = pd.DataFrame(rows)
    results.to_csv(RESULTS_DIR / "model_performance.csv", index=False)
    prediction_frame.to_csv(RESULTS_DIR / "heldout_test_predictions.csv", index=False)
    print("\nHeld-out test performance:")
    print(results.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\nSaved evaluation outputs to {RESULTS_DIR.resolve()}")
    return results


def main():
    parser = argparse.ArgumentParser(description="Evaluate the saved manuscript model on the held-out test set.")
    parser.add_argument("--data", default=str(DEFAULT_DATA_PATH), help="Path to the primary Kaggle CSV.")
    parser.add_argument("--bundle", default=str(DEFAULT_BUNDLE_PATH), help="Path to saved model bundle.")
    args = parser.parse_args()
    bundle = load_or_train_bundle(args.bundle, args.data)
    run_evaluation(bundle)


if __name__ == "__main__":
    main()
