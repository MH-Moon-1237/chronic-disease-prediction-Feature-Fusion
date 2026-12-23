"""Experiments corresponding to manuscript Sections 4.3 and 4.4 (Tables 7-14).

Every configuration uses the same stratified 80:20 split (seed 42). Imputation,
IQR limits, encoding, feature selection, scaling and resampling are fitted on
training records only. Metrics are recalculated from actual predictions; this
script does not hard-code the values printed in the manuscript.

Important: the current prose describes Sections 4.3.4 (union + ROS) and 4.3.6
(full proposed framework) with the same active components. The script reports
that duplication instead of inventing a different pipeline to force different
numbers. The manuscript's Table 10/Table 12 configuration distinction must be
clarified by the authors before final reporting.

Run: python ablation.py --data chronic_disease_prediction_dataset.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, precision_score,
    recall_score, roc_auc_score,
)
from sklearn.model_selection import train_test_split

from main import (
    DEFAULT_DATA_PATH, RANDOM_STATE, fit_feature_pipeline,
    load_dataset, make_models, positive_class_probability,
)

RESULTS_DIR = Path("results")
MODEL_ORDER = ["Decision Tree", "Random Forest", "XGBoost", "Proposed Model"]


def calculate_metrics(y_true, y_pred, y_prob) -> dict[str, float]:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "Accuracy (%)": accuracy_score(y_true, y_pred) * 100.0,
        "Precision": precision_score(y_true, y_pred, pos_label=1, zero_division=0),
        "Sensitivity": recall_score(y_true, y_pred, pos_label=1, zero_division=0),
        "Specificity": tn / (tn + fp) if (tn + fp) else 0.0,
        "F1-score": f1_score(y_true, y_pred, pos_label=1, zero_division=0),
        "AUC-ROC": roc_auc_score(y_true, y_prob) if len(np.unique(y_true)) == 2 else np.nan,
    }


def run_configuration(name, X_train, y_train, X_test, y_test, *, selection, balance_strategy, use_fusion):
    pipeline = fit_feature_pipeline(
        X_train, y_train, X_test,
        selection=selection,
        balance_strategy=balance_strategy,
        use_fusion=use_fusion,
        random_state=RANDOM_STATE,
    )
    models = make_models()
    rows, prediction_rows = [], []
    for model_name in MODEL_ORDER:
        model = models[model_name]
        model.fit(pipeline["X_train_fused"], pipeline["y_train_balanced"])
        y_pred = np.asarray(model.predict(pipeline["X_eval_fused"]), dtype=int)
        y_prob = positive_class_probability(model, pipeline["X_eval_fused"])
        rows.append({
            "Configuration": name,
            "Model": model_name,
            "Selection": selection or "None",
            "Balancing": balance_strategy,
            "Feature fusion": bool(use_fusion),
            "Selected feature count": len(pipeline["selected_features"]),
            "Model input feature count": int(pipeline["X_train_fused"].shape[1]),
            **calculate_metrics(y_test, y_pred, y_prob),
        })
        for row_idx, (actual, predicted, probability) in enumerate(zip(y_test, y_pred, y_prob)):
            prediction_rows.append({
                "Configuration": name, "Model": model_name, "Test row": row_idx,
                "Actual": int(actual), "Predicted": int(predicted),
                "Probability Yes": float(probability),
            })
    return pd.DataFrame(rows), pd.DataFrame(prediction_rows)


def run_balancing_comparison(X_train, y_train, X_test, y_test):
    """Table 14: no balancing, class weighting, SMOTE and ROS for the proposed model."""
    negative = int(np.sum(np.asarray(y_train) == 0))
    positive = int(np.sum(np.asarray(y_train) == 1))
    ratio = negative / max(positive, 1)
    strategies = [
        ("No Class Balancing", "none", False),
        ("Class Weighting", "none", True),
        ("SMOTE", "smote", False),
        ("Random Oversampling (ROS)", "ros", False),
    ]
    rows, prediction_rows = [], []
    for label, balance_strategy, class_weighting in strategies:
        pipeline = fit_feature_pipeline(
            X_train, y_train, X_test,
            selection="union", balance_strategy=balance_strategy,
            use_fusion=True, random_state=RANDOM_STATE,
        )
        model = make_models(positive_to_negative_ratio=ratio, class_weighting=class_weighting)["Proposed Model"]
        model.fit(pipeline["X_train_fused"], pipeline["y_train_balanced"])
        y_pred = np.asarray(model.predict(pipeline["X_eval_fused"]), dtype=int)
        y_prob = positive_class_probability(model, pipeline["X_eval_fused"])
        rows.append({"Class Imbalance Mitigation": label, **calculate_metrics(y_test, y_pred, y_prob)})
        for row_idx, (actual, predicted, probability) in enumerate(zip(y_test, y_pred, y_prob)):
            prediction_rows.append({
                "Class Imbalance Mitigation": label, "Test row": row_idx,
                "Actual": int(actual), "Predicted": int(predicted),
                "Probability Yes": float(probability),
            })
    return pd.DataFrame(rows), pd.DataFrame(prediction_rows)


def run_ablation(data_path: str | Path = DEFAULT_DATA_PATH):
    X, y, _ = load_dataset(data_path)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )

    # These configurations follow the active components stated in Sections 4.3.1-4.3.6.
    # Sections 4.3.4 and 4.3.6 currently describe the same setup in the manuscript.
    configurations = [
        ("4.3.1 Performance on Imbalanced Data", "union", "none", True),
        ("4.3.2 All Features Without Feature Selection", None, "ros", True),
        ("4.3.3 ANOVA-Only Feature Selection", "anova", "ros", True),
        ("4.3.4 Class Balancing With ROS", "union", "ros", True),
        ("4.3.5 Raw Features Without Fusion", "union", "ros", False),
        ("4.3.6 Full Proposed Framework", "union", "ros", True),
    ]

    all_results, all_predictions = [], []
    for name, selection, balancing, fusion in configurations:
        print(f"Running: {name}")
        results, predictions = run_configuration(
            name, X_train, y_train, X_test, y_test,
            selection=selection, balance_strategy=balancing, use_fusion=fusion,
        )
        all_results.append(results)
        all_predictions.append(predictions)

    table_7_to_12 = pd.concat(all_results, ignore_index=True)
    predictions_7_to_12 = pd.concat(all_predictions, ignore_index=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    table_7_to_12.to_csv(RESULTS_DIR / "ablation_tables_7_to_12.csv", index=False)
    predictions_7_to_12.to_csv(RESULTS_DIR / "ablation_test_predictions.csv", index=False)

    table_13 = table_7_to_12[table_7_to_12["Model"] == "Proposed Model"].copy()
    table_13.to_csv(RESULTS_DIR / "ablation_table_13.csv", index=False)

    table_14, predictions_14 = run_balancing_comparison(X_train, y_train, X_test, y_test)
    table_14.to_csv(RESULTS_DIR / "class_imbalance_table_14.csv", index=False)
    predictions_14.to_csv(RESULTS_DIR / "class_imbalance_test_predictions.csv", index=False)

    ros_row = table_7_to_12[table_7_to_12["Configuration"] == "4.3.4 Class Balancing With ROS"]
    full_row = table_7_to_12[table_7_to_12["Configuration"] == "4.3.6 Full Proposed Framework"]
    comparison_columns = ["Model", "Accuracy (%)", "Precision", "Sensitivity", "F1-score", "AUC-ROC"]
    duplicate_configuration = (
        not ros_row.empty and not full_row.empty
        and ros_row[comparison_columns].reset_index(drop=True).equals(
            full_row[comparison_columns].reset_index(drop=True)
        )
    )
    if duplicate_configuration:
        message = (
            "Sections 4.3.4 and 4.3.6 specify identical active components in the manuscript. "
            "Their outputs are therefore identical; clarify the manuscript's intended distinction "
            "before claiming separate experimental effects."
        )
        (RESULTS_DIR / "ablation_configuration_warning.txt").write_text(message, encoding="utf-8")
        print("WARNING: " + message)

    print("\nTables 7-12:")
    print(table_7_to_12.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\nTable 13:")
    print(table_13.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\nTable 14:")
    print(table_14.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\nSaved ablation outputs to {RESULTS_DIR.resolve()}")
    return table_7_to_12, table_14


def main():
    parser = argparse.ArgumentParser(description="Run manuscript ablation and class-balancing experiments.")
    parser.add_argument("--data", default=str(DEFAULT_DATA_PATH), help="Path to the primary Kaggle CSV.")
    args = parser.parse_args()
    run_ablation(args.data)


if __name__ == "__main__":
    main()
