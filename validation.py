"""Validation analyses reported in the revised manuscript.

Implements the existing manuscript analyses in one file:
- training-only stratified 10-fold CV on the 1,200 primary training records
- 95% percentile-bootstrap CIs from the 300-record held-out predictions
- paired Wilcoxon signed-rank tests with Holm correction
- held-out calibration curves and Brier scores (10 uniform bins by default)
- optional CKD independent-dataset replication (Section 5.6 / Table 16)

Run primary validation:
    python validation.py --data chronic_disease_prediction_dataset.csv

Optional CKD replication:
    python validation.py --data chronic_disease_prediction_dataset.csv \\
        --ckd-data ckd_dataset.csv --ckd-target classification

The manuscript does not currently state the bootstrap resample count or the
calibration-bin count. Defaults are explicit (10,000 resamples; 10 bins); if
these defaults are retained, report them in the manuscript.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    accuracy_score, brier_score_loss, confusion_matrix, f1_score,
    precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from statsmodels.stats.multitest import multipletests

from main import (
    DEFAULT_BUNDLE_PATH, DEFAULT_DATA_PATH, RANDOM_STATE,
    fit_feature_pipeline, load_or_train_bundle, make_models,
    positive_class_probability,
)

RESULTS_DIR = Path("results")
FIGURES_DIR = RESULTS_DIR / "figures"
MODEL_NAMES = ["Decision Tree", "Random Forest", "XGBoost", "Proposed Model"]


def _metrics(y_true, y_pred, y_prob) -> dict[str, float]:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    auc_value = roc_auc_score(y_true, y_prob) if len(np.unique(y_true)) == 2 else np.nan
    return {
        "Accuracy (%)": accuracy_score(y_true, y_pred) * 100.0,
        "Precision": precision_score(y_true, y_pred, pos_label=1, zero_division=0),
        "Sensitivity": recall_score(y_true, y_pred, pos_label=1, zero_division=0),
        "Specificity": tn / (tn + fp) if (tn + fp) else 0.0,
        "F1-score": f1_score(y_true, y_pred, pos_label=1, zero_division=0),
        "AUC-ROC": auc_value,
    }


def run_training_only_cv(bundle: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run stratified 10-fold CV on the 1,200 primary training records only."""
    X_train = bundle["X_train_raw"].reset_index(drop=True)
    y_train = np.asarray(bundle["y_train"], dtype=int)
    if len(X_train) != len(y_train):
        raise ValueError("X_train_raw and y_train have inconsistent lengths.")

    cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=RANDOM_STATE)
    fold_rows, prediction_rows = [], []
    for fold_number, (fit_indices, validation_indices) in enumerate(cv.split(X_train, y_train), start=1):
        X_fold_train = X_train.iloc[fit_indices]
        X_fold_validation = X_train.iloc[validation_indices]
        y_fold_train = y_train[fit_indices]
        y_fold_validation = y_train[validation_indices]

        # All fitted operations are confined to the fold-training partition.
        pipeline = fit_feature_pipeline(
            X_fold_train, y_fold_train, X_fold_validation,
            selection="union", balance_strategy="ros", use_fusion=True,
            random_state=RANDOM_STATE,
        )
        fold_models = make_models()
        for model_name in MODEL_NAMES:
            model = fold_models[model_name]
            model.fit(pipeline["X_train_fused"], pipeline["y_train_balanced"])
            y_pred = np.asarray(model.predict(pipeline["X_eval_fused"]), dtype=int)
            y_prob = positive_class_probability(model, pipeline["X_eval_fused"])
            metrics = _metrics(y_fold_validation, y_pred, y_prob)
            fold_rows.append({
                "Fold": fold_number,
                "Model": model_name,
                "Training records": len(fit_indices),
                "Validation records": len(validation_indices),
                "Correct predictions": int(np.sum(y_pred == y_fold_validation)),
                "Selected feature count": len(pipeline["selected_features"]),
                "Fused feature count": int(pipeline["X_train_fused"].shape[1]),
                **metrics,
            })
            for local_idx, (actual, predicted, probability) in enumerate(zip(y_fold_validation, y_pred, y_prob)):
                prediction_rows.append({
                    "Fold": fold_number,
                    "Model": model_name,
                    "Training-set row index": int(validation_indices[local_idx]),
                    "Actual": int(actual),
                    "Predicted": int(predicted),
                    "Probability Yes": float(probability),
                })
        print(f"Completed CV fold {fold_number}/10")

    fold_results = pd.DataFrame(fold_rows)
    fold_predictions = pd.DataFrame(prediction_rows)
    metric_columns = ["Accuracy (%)", "Precision", "Sensitivity", "Specificity", "F1-score", "AUC-ROC"]
    summary = fold_results.groupby("Model", sort=False)[metric_columns].agg(["mean", "std"]).reset_index()
    summary.columns = ["Model"] + [f"{metric}_{stat}" for metric, stat in summary.columns.tolist()[1:]]
    summary["SD type"] = "Sample SD"

    if len(y_train) == 1200:
        proposed_sizes = fold_results[fold_results["Model"] == "Proposed Model"]["Validation records"].tolist()
        if any(size != 120 for size in proposed_sizes):
            raise RuntimeError("The manuscript specifies ten validation folds of 120 records each.")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    fold_results.to_csv(RESULTS_DIR / "cv_fold_metrics.csv", index=False)
    fold_predictions.to_csv(RESULTS_DIR / "cv_fold_predictions.csv", index=False)
    summary.to_csv(RESULTS_DIR / "cv_metrics_summary.csv", index=False)
    _plot_cv_accuracies(fold_results)
    return fold_results, summary


def _plot_cv_accuracies(fold_results: pd.DataFrame) -> None:
    proposed = fold_results[fold_results["Model"] == "Proposed Model"].sort_values("Fold")
    mean_accuracy = proposed["Accuracy (%)"].mean()
    sample_sd = proposed["Accuracy (%)"].std(ddof=1)
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.plot(proposed["Fold"], proposed["Accuracy (%)"], marker="o", linewidth=1.8, label="Proposed model")
    ax.axhline(mean_accuracy, linestyle="--", linewidth=1.2,
               label=f"Mean = {mean_accuracy:.2f}% ± {sample_sd:.2f}%")
    ax.set_xlabel("Validation fold")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Training-only stratified 10-fold cross-validation")
    ax.set_xticks(range(1, 11))
    ax.set_ylim(0, 101)
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "Fig7_CV_accuracy.png", dpi=600, bbox_inches="tight")
    plt.close(fig)


def run_bootstrap_confidence_intervals(
    bundle: dict[str, Any], *, n_bootstrap: int = 10000, random_state: int = RANDOM_STATE
) -> pd.DataFrame:
    """Percentile-bootstrap 95% CIs by paired resampling of held-out test records."""
    y_true = np.asarray(bundle["y_test"], dtype=int)
    if len(y_true) == 0:
        raise ValueError("The held-out test set is empty.")
    rng = np.random.default_rng(random_state)
    n_test = len(y_true)
    rows = []
    for model_name in MODEL_NAMES:
        y_pred = np.asarray(bundle["predictions"][model_name], dtype=int)
        if len(y_pred) != n_test:
            raise ValueError(f"Prediction length mismatch for {model_name}.")
        sampled_indices = rng.integers(0, n_test, size=(n_bootstrap, n_test))
        bootstrap_accuracy = np.mean(y_pred[sampled_indices] == y_true[sampled_indices], axis=1) * 100.0
        lower, upper = np.percentile(bootstrap_accuracy, [2.5, 97.5])
        rows.append({
            "Model": model_name,
            "Test records": n_test,
            "Accuracy (%)": accuracy_score(y_true, y_pred) * 100.0,
            "95% CI lower (%)": float(lower),
            "95% CI upper (%)": float(upper),
            "Bootstrap resamples": n_bootstrap,
            "Bootstrap method": "Percentile; paired test-record resampling",
            "Random seed": random_state,
        })
    result = pd.DataFrame(rows)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    result.to_csv(RESULTS_DIR / "bootstrap_confidence_intervals.csv", index=False)
    return result


def run_wilcoxon_holm(fold_results: pd.DataFrame) -> pd.DataFrame:
    """Compare paired fold accuracies for proposed model vs. three baselines."""
    wide = fold_results.pivot(index="Fold", columns="Model", values="Accuracy (%)")
    if not set(MODEL_NAMES).issubset(wide.columns):
        raise ValueError("CV results do not contain all four manuscript classifiers.")
    proposed = wide["Proposed Model"].to_numpy(dtype=float)
    rows, raw_p_values = [], []
    for baseline in ["Decision Tree", "Random Forest", "XGBoost"]:
        baseline_values = wide[baseline].to_numpy(dtype=float)
        if np.allclose(proposed - baseline_values, 0.0):
            statistic, p_value = 0.0, 1.0
        else:
            test = wilcoxon(proposed, baseline_values, zero_method="pratt", alternative="two-sided", method="auto")
            statistic, p_value = float(test.statistic), float(test.pvalue)
        raw_p_values.append(p_value)
        rows.append({
            "Comparison": f"Proposed Model vs {baseline}",
            "Test": "Wilcoxon signed-rank test",
            "Paired folds": len(wide),
            "Proposed mean accuracy (%)": float(np.mean(proposed)),
            "Baseline mean accuracy (%)": float(np.mean(baseline_values)),
            "Wilcoxon statistic": statistic,
            "Reported p-value": p_value,
        })
    reject, adjusted, _, _ = multipletests(raw_p_values, method="holm")
    for row, adjusted_p, significant in zip(rows, adjusted, reject):
        row["Holm-adjusted p-value"] = float(adjusted_p)
        row["Significant at 0.05"] = bool(significant)
    result = pd.DataFrame(rows)
    result.to_csv(RESULTS_DIR / "wilcoxon_holm_comparisons.csv", index=False)
    return result


def run_calibration(bundle: dict[str, Any], *, n_bins: int = 10):
    """Calculate held-out Brier scores and reliability curves (Figure 13)."""
    y_true = np.asarray(bundle["y_test"], dtype=int)
    metric_rows, curve_rows = [], []
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    ax.plot([0, 1], [0, 1], linestyle="--", color="black", linewidth=1, label="Perfect calibration")
    for model_name in MODEL_NAMES:
        y_prob = np.asarray(bundle["probabilities"][model_name], dtype=float)
        if len(y_prob) != len(y_true):
            raise ValueError(f"Probability length mismatch for {model_name}.")
        if np.any((y_prob < 0) | (y_prob > 1)):
            raise ValueError(f"Probabilities for {model_name} fall outside [0, 1].")
        brier = brier_score_loss(y_true, y_prob)
        fraction_positive, mean_predicted = calibration_curve(y_true, y_prob, n_bins=n_bins, strategy="uniform")
        metric_rows.append({
            "Model": model_name, "Brier score": float(brier),
            "Calibration bins requested": n_bins, "Non-empty bins": len(fraction_positive),
            "Evaluation records": len(y_true),
        })
        for bin_number, (mean_probability, observed_fraction) in enumerate(zip(mean_predicted, fraction_positive), start=1):
            curve_rows.append({
                "Model": model_name, "Non-empty bin": bin_number,
                "Mean predicted probability": float(mean_probability),
                "Observed positive fraction": float(observed_fraction),
            })
        ax.plot(mean_predicted, fraction_positive, marker="o", linewidth=1.6,
                label=f"{model_name} (Brier={brier:.4f})")
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed fraction of positives")
    ax.set_title("Calibration curves on the held-out test set")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.25)
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "Fig13_calibration_curves.png", dpi=600, bbox_inches="tight")
    plt.close(fig)
    metrics, curves = pd.DataFrame(metric_rows), pd.DataFrame(curve_rows)
    metrics.to_csv(RESULTS_DIR / "calibration_brier_scores.csv", index=False)
    curves.to_csv(RESULTS_DIR / "calibration_curve_data.csv", index=False)
    return metrics, curves


def _encode_ckd_target(target: pd.Series) -> np.ndarray:
    """Encode common CKD/not-CKD labels with CKD=1; reject ambiguous labels."""
    if target.isna().any():
        raise ValueError("CKD target contains missing values.")
    values = list(pd.unique(target))
    if len(values) != 2:
        raise ValueError(f"Expected a binary CKD target; found {values!r}.")
    try:
        numeric = {int(v) for v in values}
        if numeric == {0, 1}:
            return target.astype(int).to_numpy()
    except (TypeError, ValueError):
        pass
    mapping = {}
    for value in values:
        token = str(value).strip().casefold().replace("_", "").replace("-", "").replace(" ", "")
        if token in {"ckd", "yes", "positive", "1", "true"}:
            mapping[value] = 1
        elif token in {"notckd", "nonckd", "nockd", "no", "negative", "0", "false"}:
            mapping[value] = 0
    if set(mapping.values()) != {0, 1}:
        raise ValueError(f"Could not safely map CKD target labels: {values!r}. Check --ckd-target values.")
    return target.map(mapping).astype(int).to_numpy()


def run_ckd_replication(ckd_data_path: str | Path, target_column: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Optional Section 5.6 replication on CKD using Age, BloodPressure, Glucose."""
    frame = pd.read_csv(ckd_data_path)
    if target_column not in frame.columns:
        raise KeyError(f"CKD target column {target_column!r} is not in {list(frame.columns)}")
    feature_columns = ["Age", "BloodPressure", "Glucose"]
    missing = [c for c in feature_columns if c not in frame.columns]
    if missing:
        raise KeyError(f"CKD dataset is missing manuscript-aligned features: {missing}")
    X = frame[feature_columns].apply(pd.to_numeric, errors="coerce")
    y = _encode_ckd_target(frame[target_column])
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )

    pipeline = fit_feature_pipeline(
        X_train, y_train, X_test, selection="union", balance_strategy="ros",
        use_fusion=True, random_state=RANDOM_STATE,
    )
    model = make_models()["Proposed Model"]
    model.fit(pipeline["X_train_fused"], pipeline["y_train_balanced"])
    y_pred = np.asarray(model.predict(pipeline["X_eval_fused"]), dtype=int)
    y_prob = positive_class_probability(model, pipeline["X_eval_fused"])
    test_metrics = pd.DataFrame([{
        "Dataset": "Chronic Kidney Disease Dataset",
        "Records": len(frame), "Training records": len(y_train), "Testing records": len(y_test),
        "Aligned features": ", ".join(feature_columns),
        **_metrics(y_test, y_pred, y_prob),
    }])

    cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=RANDOM_STATE)
    fold_rows = []
    for fold, (fit_idx, val_idx) in enumerate(cv.split(X_train, y_train), start=1):
        fold_pipeline = fit_feature_pipeline(
            X_train.iloc[fit_idx], y_train[fit_idx], X_train.iloc[val_idx],
            selection="union", balance_strategy="ros", use_fusion=True,
            random_state=RANDOM_STATE,
        )
        fold_model = make_models()["Proposed Model"]
        fold_model.fit(fold_pipeline["X_train_fused"], fold_pipeline["y_train_balanced"])
        fold_pred = np.asarray(fold_model.predict(fold_pipeline["X_eval_fused"]), dtype=int)
        fold_prob = positive_class_probability(fold_model, fold_pipeline["X_eval_fused"])
        fold_rows.append({"Fold": fold, "Training records": len(fit_idx),
                          "Validation records": len(val_idx), **_metrics(y_train[val_idx], fold_pred, fold_prob)})
    cv_results = pd.DataFrame(fold_rows)
    cv_summary = pd.DataFrame([{
        "CV mean accuracy (%)": cv_results["Accuracy (%)"].mean(),
        "CV sample SD (%)": cv_results["Accuracy (%)"].std(ddof=1),
        "Folds": 10,
    }])
    test_metrics = pd.concat([test_metrics, cv_summary], axis=1)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    test_metrics.to_csv(RESULTS_DIR / "ckd_replication_table16.csv", index=False)
    cv_results.to_csv(RESULTS_DIR / "ckd_replication_cv_folds.csv", index=False)
    print("\nCKD independent dataset replication:")
    print(test_metrics.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    return test_metrics, cv_results


def run_validation(
    data_path: str | Path = DEFAULT_DATA_PATH,
    bundle_path: str | Path = DEFAULT_BUNDLE_PATH,
    *, n_bootstrap: int = 10000, n_bins: int = 10,
    ckd_data_path: str | Path | None = None, ckd_target: str | None = None,
) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    bundle = load_or_train_bundle(bundle_path=bundle_path, data_path=data_path)

    print("\n[1/4] Training-only stratified 10-fold cross-validation")
    fold_results, cv_summary = run_training_only_cv(bundle)
    print(cv_summary.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print("\n[2/4] 95% bootstrap confidence intervals for held-out test accuracy")
    bootstrap = run_bootstrap_confidence_intervals(bundle, n_bootstrap=n_bootstrap)
    print(bootstrap.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print("\n[3/4] Paired Wilcoxon tests with Holm correction")
    statistical = run_wilcoxon_holm(fold_results)
    print(statistical.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print("\n[4/4] Held-out calibration curves and Brier scores")
    calibration, _ = run_calibration(bundle, n_bins=n_bins)
    print(calibration.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    # Reconciled Table 15: held-out test accuracy/CIs and paired-fold p-values.
    table15 = bootstrap.merge(
        statistical[["Comparison", "Reported p-value", "Holm-adjusted p-value", "Significant at 0.05"]],
        how="left", left_on="Model", right_on="Comparison"
    )
    # Match baseline comparison p-values to their corresponding model rows.
    for baseline in ["Decision Tree", "Random Forest", "XGBoost"]:
        match = statistical[statistical["Comparison"] == f"Proposed Model vs {baseline}"]
        if not match.empty:
            idx = table15[table15["Model"] == baseline].index
            if len(idx):
                table15.loc[idx, "Reported p-value"] = match.iloc[0]["Reported p-value"]
                table15.loc[idx, "Holm-adjusted p-value"] = match.iloc[0]["Holm-adjusted p-value"]
                table15.loc[idx, "Significant at 0.05"] = match.iloc[0]["Significant at 0.05"]
    table15 = table15.drop(columns=["Comparison"], errors="ignore")
    table15.to_csv(RESULTS_DIR / "table15_recomputed.csv", index=False)

    if ckd_data_path:
        if not ckd_target:
            raise ValueError("When --ckd-data is provided, also provide --ckd-target.")
        print("\nOptional CKD independent dataset replication (Section 5.6 / Table 16)")
        run_ckd_replication(ckd_data_path, ckd_target)

    print(f"\nValidation outputs saved in: {RESULTS_DIR.resolve()}")
    print(f"Figures saved in: {FIGURES_DIR.resolve()}")


def main():
    parser = argparse.ArgumentParser(description="Run manuscript CV, bootstrap, statistical, calibration and optional CKD analyses.")
    parser.add_argument("--data", default=str(DEFAULT_DATA_PATH), help="Path to primary Kaggle CSV.")
    parser.add_argument("--bundle", default=str(DEFAULT_BUNDLE_PATH), help="Path to saved primary model bundle.")
    parser.add_argument("--bootstrap", type=int, default=10000, help="Number of bootstrap resamples for 95% CI.")
    parser.add_argument("--bins", type=int, default=10, help="Number of uniform calibration bins.")
    parser.add_argument("--ckd-data", default=None, help="Optional CKD CSV for Section 5.6 replication.")
    parser.add_argument("--ckd-target", default=None, help="Target column name in the CKD CSV.")
    args = parser.parse_args()
    if args.bootstrap < 100:
        parser.error("--bootstrap should be at least 100.")
    if args.bins < 2:
        parser.error("--bins must be at least 2.")
    run_validation(args.data, args.bundle, n_bootstrap=args.bootstrap, n_bins=args.bins,
                   ckd_data_path=args.ckd_data, ckd_target=args.ckd_target)


if __name__ == "__main__":
    main()
