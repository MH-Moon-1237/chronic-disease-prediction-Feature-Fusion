"""SHAP and LIME explanations for the complete RF-XGBoost soft-voting model.

SHAP uses a model-agnostic permutation explainer on the complete
VotingClassifier's predicted class probabilities. The background sample is
selected from the original (unresampled) training distribution.

LIME explains the same ensemble from the selected predictors. Nominal
predictors (Gender, Smoking, AlcoholIntake, DietQuality and FamilyHistory)
are explicitly treated as categorical; numeric continuous predictors retain
their training-fitted scaling. The 28 pairwise interaction terms are rebuilt
inside the LIME prediction function.

Run main.py first, or run this file directly to train if no model bundle exists.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from main import DEFAULT_BUNDLE_PATH, DEFAULT_DATA_PATH, load_or_train_bundle

RESULTS_DIR = Path("results")
FIGURES_DIR = RESULTS_DIR / "figures"


def _class_specific_explanation(shap, explanation, class_index: int):
    values = np.asarray(explanation.values)
    base_values = np.asarray(explanation.base_values)
    if values.ndim == 3:
        class_values = values[:, :, class_index]
    elif values.ndim == 2:
        class_values = values
    else:
        raise ValueError(f"Unexpected SHAP values shape: {values.shape}")
    if base_values.ndim == 2:
        class_base = base_values[:, class_index]
    elif base_values.ndim == 1:
        class_base = base_values
    else:
        class_base = np.repeat(float(np.ravel(base_values)[0]), class_values.shape[0])
    return shap.Explanation(
        values=class_values,
        base_values=class_base,
        data=explanation.data,
        feature_names=explanation.feature_names,
    )


def _save_shap_force_plot(shap, explanation, filename: Path) -> None:
    plt.figure(figsize=(12, 3.5))
    shap.plots.force(explanation, matplotlib=True, show=False)
    plt.savefig(filename, dpi=600, bbox_inches="tight")
    plt.close()


def _lime_categorical_metadata(pipeline: dict, raw_feature_names: list[str]):
    """Return LIME categorical column indices and encoded-category labels."""
    preprocessing = pipeline["preprocessing_state"]
    categorical_columns = set(preprocessing.get("categorical_columns", []))
    categories_by_column = preprocessing.get("categorical_categories", {})
    categorical_features = []
    categorical_names = {}
    for feature_index, feature_name in enumerate(raw_feature_names):
        if feature_name in categorical_columns:
            categorical_features.append(feature_index)
            categories = categories_by_column.get(feature_name, [])
            categorical_names[feature_index] = {
                code: str(category) for code, category in enumerate(categories)
            }
            categorical_names[feature_index][-1] = "Unknown category"
    return categorical_features, categorical_names


def run_xai(
    bundle: dict,
    *,
    max_shap_samples: int = 300,
    background_size: int = 100,
    lime_num_samples: int = 5000,
) -> None:
    try:
        import shap
        from lime.lime_tabular import LimeTabularExplainer
    except ImportError as exc:
        raise ImportError("Install both explainability packages with: pip install shap lime") from exc

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    model = bundle["models"]["Proposed Model"]
    pipeline = bundle["pipeline"]
    test_data = bundle["test_data"]
    feature_info = bundle["feature_information"]

    X_test_fused = np.asarray(test_data["X_test_fused"], dtype=float)
    X_train_fused = np.asarray(test_data["X_train_fused_unbalanced"], dtype=float)
    X_test_scaled = np.asarray(test_data["X_test_scaled"], dtype=float)
    X_train_scaled = np.asarray(test_data["X_train_scaled"], dtype=float)
    y_test = np.asarray(bundle["y_test"], dtype=int)
    y_pred = np.asarray(bundle["predictions"]["Proposed Model"], dtype=int)
    raw_feature_names = list(feature_info["selected_features"])
    fused_feature_names = list(feature_info["feature_names"])

    if X_test_fused.shape[1] != len(fused_feature_names):
        raise ValueError("Fused feature-name count does not match the saved model input.")
    if X_train_scaled.shape[1] != len(raw_feature_names):
        raise ValueError("Raw feature-name count does not match the saved training matrix.")

    # SHAP: complete soft-voting ensemble, probability output, original train background.
    rng = np.random.default_rng(42)
    bg_n = min(background_size, len(X_train_fused))
    bg_indices = rng.choice(len(X_train_fused), size=bg_n, replace=False)
    background = X_train_fused[bg_indices]
    explain_n = min(max_shap_samples, len(X_test_fused))
    explain_X = X_test_fused[:explain_n]
    masker = shap.maskers.Independent(background)
    explainer = shap.Explainer(
        model.predict_proba,
        masker,
        algorithm="permutation",
        output_names=["No Disease", "Yes Disease"],
    )
    max_evals = max(2 * X_test_fused.shape[1] + 1, 75)
    shap_values = explainer(explain_X, max_evals=max_evals)
    class0 = _class_specific_explanation(shap, shap_values, 0)
    class1 = _class_specific_explanation(shap, shap_values, 1)

    for explanation, label, filename in [
        (class0, "Class 0 (No Disease)", "Fig8_SHAP_summary_class0.png"),
        (class1, "Class 1 (Yes Disease)", "Fig9_SHAP_summary_class1.png"),
    ]:
        plt.figure(figsize=(10, 7))
        shap.summary_plot(
            explanation.values,
            explanation.data,
            feature_names=fused_feature_names,
            show=False,
            max_display=min(20, len(fused_feature_names)),
        )
        plt.title(f"SHAP summary: {label}")
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / filename, dpi=600, bbox_inches="tight")
        plt.close()

    # Select one representative correctly predicted example per class, if available.
    selected_examples, selected_rows = [], []
    for class_id, label, class_explanation in [(0, "class0", class0), (1, "class1", class1)]:
        candidates = np.where((y_pred[:explain_n] == class_id) & (y_test[:explain_n] == class_id))[0]
        if len(candidates) == 0:
            candidates = np.where(y_pred[:explain_n] == class_id)[0]
        if len(candidates):
            sample_index = int(candidates[0])
            selected_examples.append((sample_index, label, class_explanation))
            selected_rows.append({
                "Test row index": sample_index,
                "Explanation class": label,
                "Actual label": int(y_test[sample_index]),
                "Predicted label": int(y_pred[sample_index]),
                "Predicted probability Yes": float(bundle["probabilities"]["Proposed Model"][sample_index]),
            })

    for sample_index, label, class_explanation in selected_examples:
        local_explanation = shap.Explanation(
            values=class_explanation.values[sample_index],
            base_values=class_explanation.base_values[sample_index],
            data=class_explanation.data[sample_index],
            feature_names=fused_feature_names,
        )
        output_name = "Fig10_SHAP_force_class0.png" if label == "class0" else "Fig11_SHAP_force_class1.png"
        _save_shap_force_plot(shap, local_explanation, FIGURES_DIR / output_name)
    pd.DataFrame(selected_rows).to_csv(RESULTS_DIR / "xai_selected_examples.csv", index=False)

    # LIME: explain the same ensemble using selected predictors and a wrapper
    # that reconstructs the fitted pairwise-interaction representation.
    polynomial = pipeline["polynomial"]
    interaction_scaler = pipeline["interaction_scaler"]
    n_raw = len(raw_feature_names)

    def lime_predict_proba(raw_rows):
        raw_rows = np.asarray(raw_rows, dtype=float)
        if polynomial is None or interaction_scaler is None:
            fused_rows = raw_rows
        else:
            polynomial_all = polynomial.transform(raw_rows)
            interaction_values = polynomial_all[:, n_raw:]
            interaction_scaled = interaction_scaler.transform(interaction_values)
            fused_rows = np.hstack([raw_rows, interaction_scaled])
        return model.predict_proba(fused_rows)

    categorical_features, categorical_names = _lime_categorical_metadata(pipeline, raw_feature_names)
    lime_explainer = LimeTabularExplainer(
        training_data=X_train_scaled,
        feature_names=raw_feature_names,
        class_names=["No Disease", "Yes Disease"],
        categorical_features=categorical_features,
        categorical_names=categorical_names,
        mode="classification",
        discretize_continuous=True,
        random_state=42,
    )

    # Aggregate by original feature index (not by sample-specific threshold text).
    # The manuscript discusses mean feature-contribution weights for both classes.
    contribution_sums = {0: np.zeros(len(raw_feature_names)), 1: np.zeros(len(raw_feature_names))}
    contribution_counts = {0: np.zeros(len(raw_feature_names)), 1: np.zeros(len(raw_feature_names))}
    for row in X_test_scaled:
        explanation = lime_explainer.explain_instance(
            row,
            lime_predict_proba,
            num_features=min(7, len(raw_feature_names)),
            labels=[0, 1],
            num_samples=lime_num_samples,
        )
        for class_id in (0, 1):
            for feature_index, weight in explanation.as_map().get(class_id, []):
                contribution_sums[class_id][feature_index] += float(weight)
                contribution_counts[class_id][feature_index] += 1

    lime_rows = []
    for class_id, class_label in [(0, "No Disease"), (1, "Yes Disease")]:
        means = np.divide(
            contribution_sums[class_id],
            contribution_counts[class_id],
            out=np.zeros_like(contribution_sums[class_id]),
            where=contribution_counts[class_id] > 0,
        )
        order = np.argsort(np.abs(means))[::-1]
        for rank, feature_index in enumerate(order[:min(8, len(order))], start=1):
            lime_rows.append({
                "Class": class_label,
                "Rank": rank,
                "Feature": raw_feature_names[int(feature_index)],
                "Mean contribution": float(means[feature_index]),
                "Number of explanations containing feature": int(contribution_counts[class_id][feature_index]),
            })

    lime_df = pd.DataFrame(lime_rows)
    lime_df.to_csv(RESULTS_DIR / "lime_mean_feature_contributions.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(14, 7))
    for ax, class_label, title in zip(
        axes,
        ["No Disease", "Yes Disease"],
        ["(a) Class 0: No Disease", "(b) Class 1: Yes Disease"],
    ):
        subset = lime_df[lime_df["Class"] == class_label].sort_values("Mean contribution")
        ax.barh(subset["Feature"], subset["Mean contribution"])
        ax.axvline(0, linewidth=1)
        ax.set_title(title)
        ax.set_xlabel("Mean LIME contribution weight")
        ax.grid(axis="x", linestyle="--", alpha=0.3)
        ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "Fig12_LIME_contributions.png", dpi=600, bbox_inches="tight")
    plt.close(fig)

    (RESULTS_DIR / "xai_configuration.txt").write_text(
        "SHAP explainer: model-agnostic permutation explainer\n"
        "Explained model: complete RF-XGBoost soft-voting VotingClassifier\n"
        "Output scale: predicted class probabilities\n"
        f"Background: {bg_n} unresampled training records, sampled with seed 42\n"
        f"Explained test records: {explain_n}\n"
        f"LIME categorical feature names: {', '.join(raw_feature_names[i] for i in categorical_features)}\n"
        f"LIME samples per instance: {lime_num_samples}\n"
        "LIME contribution aggregation: mean by original feature index, separately for both classes\n",
        encoding="utf-8",
    )
    print("SHAP: full RF-XGBoost soft-voting ensemble; output = class probabilities.")
    print(f"SHAP background: {bg_n} original training records; explained: {explain_n} test records.")
    print(f"LIME categorical features: {[raw_feature_names[i] for i in categorical_features]}")
    print(f"Saved XAI outputs to {FIGURES_DIR.resolve()}")


def main():
    parser = argparse.ArgumentParser(description="Generate manuscript SHAP and LIME explanations.")
    parser.add_argument("--data", default=str(DEFAULT_DATA_PATH), help="Path to primary Kaggle CSV.")
    parser.add_argument("--bundle", default=str(DEFAULT_BUNDLE_PATH), help="Path to saved model bundle.")
    parser.add_argument("--shap-samples", type=int, default=300, help="Number of held-out rows to explain with SHAP.")
    parser.add_argument("--background", type=int, default=100, help="Number of original training rows for SHAP background.")
    parser.add_argument("--lime-samples", type=int, default=5000, help="Perturbation samples per LIME instance.")
    args = parser.parse_args()
    bundle = load_or_train_bundle(args.bundle, args.data)
    run_xai(bundle, max_shap_samples=args.shap_samples,
            background_size=args.background, lime_num_samples=args.lime_samples)


if __name__ == "__main__":
    main()
