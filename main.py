"""Primary implementation for the manuscript's chronic-disease framework.

Pipeline implemented exactly as described in the revised manuscript:
- 80:20 stratified train/test split (random_state=42)
- training-only imputation, IQR capping, categorical encoding and feature selection
- ANOVA F-test + Mutual Information top-7 union selection
- standardization of numeric predictors; nominal predictors remain unscaled
- Random Oversampling on training data only
- eight raw predictors + 28 pairwise interactions (when eight are selected)
- Decision Tree, Random Forest, XGBoost and RF-XGBoost soft voting

Run:
    python main.py --data chronic_disease_prediction_dataset.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from imblearn.over_sampling import RandomOverSampler, SMOTE
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OrdinalEncoder, PolynomialFeatures, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

RANDOM_STATE = 42
TARGET_COLUMN = "HasChronicDisease"
ID_COLUMNS = ("Patient_ID",)
# These are nominal variables in Table 2. Preserve their encoded category values
# rather than treating them as continuous measurements during standardization.
NOMINAL_COLUMNS = {"Gender", "Smoking", "AlcoholIntake", "DietQuality", "FamilyHistory"}
DEFAULT_DATA_PATH = Path("chronic_disease_prediction_dataset.csv")
DEFAULT_BUNDLE_PATH = Path("results/model_bundle.joblib")
RESULTS_DIR = Path("results")
FIGURES_DIR = RESULTS_DIR / "figures"


def encode_binary_target(target: pd.Series) -> tuple[pd.Series, dict[str, int]]:
    """Encode the dataset-provided binary label as No=0 and Yes=1."""
    if target.isna().any():
        raise ValueError(f"Target column {TARGET_COLUMN!r} contains missing values.")
    unique_values = list(pd.unique(target))
    if len(unique_values) != 2:
        raise ValueError(f"Expected exactly two target classes; found {unique_values!r}.")

    try:
        numeric_values = {int(v) for v in unique_values}
        if numeric_values == {0, 1}:
            encoded = target.astype(int)
            return encoded, {str(v): int(v) for v in unique_values}
    except (TypeError, ValueError):
        pass

    mapping: dict[Any, int] = {}
    for value in unique_values:
        label = str(value).strip().casefold()
        if label in {"no", "no disease", "healthy", "negative", "false", "0"} or label.startswith("no "):
            mapping[value] = 0
        elif label in {"yes", "yes disease", "has disease", "disease", "positive", "true", "1"} or label.startswith("yes "):
            mapping[value] = 1
    if set(mapping.values()) != {0, 1}:
        ordered = sorted(unique_values, key=lambda value: str(value))
        mapping = {ordered[0]: 0, ordered[1]: 1}
    return target.map(mapping).astype(int), {str(k): v for k, v in mapping.items()}


def load_dataset(data_path: str | Path = DEFAULT_DATA_PATH) -> tuple[pd.DataFrame, pd.Series, dict[str, int]]:
    """Load the Kaggle dataset and separate predictors from its supplied label."""
    path = Path(data_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path.resolve()}\n"
            "Place chronic_disease_prediction_dataset.csv in the project folder "
            "or pass --data /path/to/file.csv."
        )
    frame = pd.read_csv(path)
    if TARGET_COLUMN not in frame.columns:
        raise KeyError(f"Required target column {TARGET_COLUMN!r} is missing.")
    y, target_mapping = encode_binary_target(frame[TARGET_COLUMN])
    drop_columns = [column for column in ID_COLUMNS if column in frame.columns]
    X = frame.drop(columns=drop_columns + [TARGET_COLUMN]).copy()
    if X.empty:
        raise ValueError("No predictor columns remain after removing ID and target columns.")
    return X, y, target_mapping


def save_dataset_audit(data_path: str | Path, X: pd.DataFrame, y: pd.Series) -> None:
    """Save basic missing-value and exact-duplicate checks for reproducibility."""
    raw = pd.read_csv(data_path)
    combined = pd.concat([X.reset_index(drop=True), y.rename(TARGET_COLUMN).reset_index(drop=True)], axis=1)
    audit = pd.DataFrame([
        {"Check": "Number of records", "Result": int(len(raw))},
        {"Check": "Number of predictor columns after ID removal", "Result": int(X.shape[1])},
        {"Check": "Missing cells in raw file", "Result": int(raw.isna().sum().sum())},
        {"Check": "Exact duplicate rows including target", "Result": int(combined.duplicated().sum())},
        {"Check": "Target label column", "Result": TARGET_COLUMN},
        {"Check": "Target classes after encoding", "Result": "No=0; Yes=1"},
    ])
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    audit.to_csv(RESULTS_DIR / "dataset_audit.csv", index=False)


def save_descriptive_figures(X: pd.DataFrame, y: pd.Series) -> None:
    """Create manuscript-style data-distribution and class-distribution figures."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    numeric = X.select_dtypes(include=[np.number])
    if not numeric.empty:
        columns = list(numeric.columns)
        ncols = 2
        nrows = int(np.ceil(len(columns) / ncols))
        fig, axes = plt.subplots(nrows, ncols, figsize=(11, max(7, 3.0 * nrows)))
        axes = np.asarray(axes).reshape(-1)
        for ax, column in zip(axes, columns):
            ax.hist(numeric[column].dropna(), bins=20, edgecolor="black", linewidth=0.35)
            ax.set_title(column)
            ax.set_xlabel(column)
            ax.set_ylabel("Frequency")
        for ax in axes[len(columns):]:
            ax.axis("off")
        fig.tight_layout()
        fig.savefig(FIGURES_DIR / "Fig2_numeric_distributions.png", dpi=600, bbox_inches="tight")
        plt.close(fig)


def save_ros_distribution_figure(y_before, y_after) -> None:
    """Create Figure 3 with class counts before and after training-only ROS."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    before = pd.Series(np.asarray(y_before, dtype=int)).value_counts().reindex([0, 1], fill_value=0)
    after = pd.Series(np.asarray(y_after, dtype=int)).value_counts().reindex([0, 1], fill_value=0)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    for ax, counts, title in zip(
        axes, [before, after], ["Before Random Oversampling", "After Random Oversampling"]
    ):
        ax.bar(["No Disease", "Yes Disease"], counts.values, edgecolor="black", linewidth=0.4)
        ax.set_ylabel("Number of training records")
        ax.set_title(title)
        for i, value in enumerate(counts.values):
            ax.text(i, value, str(int(value)), ha="center", va="bottom")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "Fig3_class_distribution_before_after_ROS.png", dpi=600, bbox_inches="tight")
    plt.close(fig)


def _fit_preprocessing(
    X_train_raw: pd.DataFrame,
    X_eval_raw: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Fit imputers, IQR limits and category encoding on training data only."""
    X_train_raw = X_train_raw.copy()
    X_eval_raw = X_eval_raw.copy()
    columns = list(X_train_raw.columns)
    nominal_columns = [c for c in columns if c in NOMINAL_COLUMNS]
    numeric_columns = [
        c for c in columns
        if c not in nominal_columns and pd.api.types.is_numeric_dtype(X_train_raw[c])
    ]
    categorical_columns = [c for c in columns if c not in numeric_columns]

    train_processed = pd.DataFrame(index=X_train_raw.index)
    eval_processed = pd.DataFrame(index=X_eval_raw.index)
    state: dict[str, Any] = {
        "numeric_columns": numeric_columns,
        "categorical_columns": categorical_columns,
        "nominal_columns": nominal_columns,
        "input_columns": columns,
    }

    if numeric_columns:
        numeric_imputer = SimpleImputer(strategy="median")
        train_numeric = pd.DataFrame(
            numeric_imputer.fit_transform(X_train_raw[numeric_columns]),
            columns=numeric_columns, index=X_train_raw.index,
        )
        eval_numeric = pd.DataFrame(
            numeric_imputer.transform(X_eval_raw[numeric_columns]),
            columns=numeric_columns, index=X_eval_raw.index,
        )
        q1, q3 = train_numeric.quantile(0.25), train_numeric.quantile(0.75)
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        train_processed[numeric_columns] = train_numeric.clip(lower=lower, upper=upper, axis="columns")
        eval_processed[numeric_columns] = eval_numeric.clip(lower=lower, upper=upper, axis="columns")
        state.update({"numeric_imputer": numeric_imputer, "iqr_lower": lower.to_dict(), "iqr_upper": upper.to_dict()})

    if categorical_columns:
        # Treat nominal predictors as categorical even if a source CSV stores them as 0/1 codes.
        train_cat_raw = X_train_raw[categorical_columns].astype("object")
        eval_cat_raw = X_eval_raw[categorical_columns].astype("object")
        categorical_imputer = SimpleImputer(strategy="most_frequent")
        train_cat = categorical_imputer.fit_transform(train_cat_raw)
        eval_cat = categorical_imputer.transform(eval_cat_raw)
        encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        train_encoded = encoder.fit_transform(train_cat)
        eval_encoded = encoder.transform(eval_cat)
        train_processed[categorical_columns] = train_encoded
        eval_processed[categorical_columns] = eval_encoded
        state.update({
            "categorical_imputer": categorical_imputer,
            "categorical_encoder": encoder,
            "categorical_categories": {
                col: [str(v) for v in cats]
                for col, cats in zip(categorical_columns, encoder.categories_)
            },
        })

    train_processed = train_processed[columns].astype(float)
    eval_processed = eval_processed[columns].astype(float)
    return train_processed, eval_processed, state


def _mutual_info_score_func(X, y):
    """Top-level picklable deterministic MI scoring function."""
    return mutual_info_classif(X, y, random_state=RANDOM_STATE)


def _select_features(
    X_train: pd.DataFrame,
    y_train: pd.Series | np.ndarray,
    selection: str | None,
) -> tuple[list[str], dict[str, Any]]:
    """Fit ANOVA and MI top-7 selectors on training data; retain their union."""
    if selection is None or selection == "none":
        return list(X_train.columns), {
            "anova_features": [], "mi_features": [],
            "anova_scores": np.full(X_train.shape[1], np.nan),
            "mi_scores": np.full(X_train.shape[1], np.nan),
            "mi_scores_normalized": np.full(X_train.shape[1], np.nan),
        }
    k = min(7, X_train.shape[1])
    anova_selector = SelectKBest(score_func=f_classif, k=k).fit(X_train, y_train)
    mi_selector = SelectKBest(score_func=_mutual_info_score_func, k=k).fit(X_train, y_train)
    anova_features = [c for c, keep in zip(X_train.columns, anova_selector.get_support()) if keep]
    mi_features = [c for c, keep in zip(X_train.columns, mi_selector.get_support()) if keep]
    if selection == "anova":
        selected = anova_features
    elif selection == "mi":
        selected = mi_features
    elif selection == "union":
        chosen = set(anova_features) | set(mi_features)
        selected = [c for c in X_train.columns if c in chosen]
    else:
        raise ValueError("selection must be 'union', 'anova', 'mi', 'none', or None.")

    anova_scores = np.asarray(anova_selector.scores_, dtype=float)
    mi_scores = np.asarray(mi_selector.scores_, dtype=float)
    mi_max = np.nanmax(mi_scores) if np.isfinite(mi_scores).any() else np.nan
    mi_norm = mi_scores / mi_max if np.isfinite(mi_max) and mi_max > 0 else np.zeros_like(mi_scores)
    return selected, {
        "anova_selector": anova_selector, "mi_selector": mi_selector,
        "anova_features": anova_features, "mi_features": mi_features,
        "anova_scores": anova_scores, "mi_scores": mi_scores,
        "mi_scores_normalized": mi_norm,
    }


def fit_feature_pipeline(
    X_train_raw: pd.DataFrame,
    y_train: pd.Series | np.ndarray,
    X_eval_raw: pd.DataFrame,
    *,
    selection: str | None = "union",
    balance_strategy: str = "ros",
    use_fusion: bool = True,
    random_state: int = RANDOM_STATE,
) -> dict[str, Any]:
    """Fit every data-dependent operation on training records only."""
    y_train_array = np.asarray(y_train).astype(int)
    X_train_processed, X_eval_processed, preprocessing_state = _fit_preprocessing(X_train_raw, X_eval_raw)
    selected_features, selection_state = _select_features(X_train_processed, y_train_array, selection)
    X_train_selected = X_train_processed[selected_features]
    X_eval_selected = X_eval_processed[selected_features]

    scaled_columns = [c for c in selected_features if c in preprocessing_state["numeric_columns"]]
    unscaled_categorical_columns = [c for c in selected_features if c not in scaled_columns]
    X_train_scaled_frame = X_train_selected.copy()
    X_eval_scaled_frame = X_eval_selected.copy()
    scaler = None
    if scaled_columns:
        scaler = StandardScaler()
        X_train_scaled_frame.loc[:, scaled_columns] = scaler.fit_transform(X_train_selected[scaled_columns])
        X_eval_scaled_frame.loc[:, scaled_columns] = scaler.transform(X_eval_selected[scaled_columns])
    X_train_scaled = X_train_scaled_frame.to_numpy(dtype=float)
    X_eval_scaled = X_eval_scaled_frame.to_numpy(dtype=float)

    if balance_strategy == "ros":
        sampler = RandomOverSampler(random_state=random_state)
        X_train_balanced, y_train_balanced = sampler.fit_resample(X_train_scaled, y_train_array)
    elif balance_strategy == "smote":
        sampler = SMOTE(random_state=random_state)
        X_train_balanced, y_train_balanced = sampler.fit_resample(X_train_scaled, y_train_array)
    elif balance_strategy == "none":
        sampler = None
        X_train_balanced, y_train_balanced = X_train_scaled.copy(), y_train_array.copy()
    else:
        raise ValueError("balance_strategy must be 'ros', 'smote', or 'none'.")

    polynomial = None
    interaction_scaler = None
    interaction_feature_names: list[str] = []
    if use_fusion:
        polynomial = PolynomialFeatures(degree=2, interaction_only=True, include_bias=False)
        n_raw = len(selected_features)
        train_poly_all = polynomial.fit_transform(X_train_balanced)
        eval_poly_all = polynomial.transform(X_eval_scaled)
        # sklearn includes the main effects; slice them away to retain unique i<j terms only.
        train_interactions = train_poly_all[:, n_raw:]
        eval_interactions = eval_poly_all[:, n_raw:]
        train_unbalanced_interactions = polynomial.transform(X_train_scaled)[:, n_raw:]
        if train_interactions.shape[1]:
            interaction_scaler = StandardScaler()
            train_interactions_scaled = interaction_scaler.fit_transform(train_interactions)
            eval_interactions_scaled = interaction_scaler.transform(eval_interactions)
            train_unbalanced_interactions_scaled = interaction_scaler.transform(train_unbalanced_interactions)
            interaction_feature_names = list(polynomial.get_feature_names_out(selected_features))[n_raw:]
            X_train_fused = np.hstack([X_train_balanced, train_interactions_scaled])
            X_train_fused_unbalanced = np.hstack([X_train_scaled, train_unbalanced_interactions_scaled])
            X_eval_fused = np.hstack([X_eval_scaled, eval_interactions_scaled])
        else:
            X_train_fused = X_train_balanced.copy()
            X_train_fused_unbalanced = X_train_scaled.copy()
            X_eval_fused = X_eval_scaled.copy()
    else:
        X_train_fused = X_train_balanced.copy()
        X_train_fused_unbalanced = X_train_scaled.copy()
        X_eval_fused = X_eval_scaled.copy()

    feature_names = list(selected_features) + interaction_feature_names
    return {
        "X_train_processed": X_train_selected,
        "X_eval_processed": X_eval_selected,
        "X_train_scaled": X_train_scaled,
        "X_eval_scaled": X_eval_scaled,
        "X_train_balanced": X_train_balanced,
        "y_train_balanced": np.asarray(y_train_balanced),
        "X_train_fused": X_train_fused,
        "X_train_fused_unbalanced": X_train_fused_unbalanced,
        "X_eval_fused": X_eval_fused,
        "selected_features": selected_features,
        "feature_names": feature_names,
        "anova_features": selection_state.get("anova_features", []),
        "mi_features": selection_state.get("mi_features", []),
        "anova_scores": selection_state.get("anova_scores", []),
        "mi_scores": selection_state.get("mi_scores", []),
        "mi_scores_normalized": selection_state.get("mi_scores_normalized", []),
        "preprocessing_state": preprocessing_state,
        "scaler": scaler,
        "scaled_columns": scaled_columns,
        "unscaled_categorical_columns": unscaled_categorical_columns,
        "sampler": sampler,
        "polynomial": polynomial,
        "interaction_scaler": interaction_scaler,
        "selection": selection,
        "balance_strategy": balance_strategy,
        "use_fusion": use_fusion,
    }


def make_models(*, positive_to_negative_ratio: float = 1.0, class_weighting: bool = False) -> dict[str, Any]:
    """Create the manuscript's DT, RF, XGBoost and RF-XGBoost soft-voting models."""
    class_weight = "balanced" if class_weighting else None
    dt = DecisionTreeClassifier(max_depth=14, criterion="gini", class_weight=class_weight, random_state=RANDOM_STATE)
    rf = RandomForestClassifier(n_estimators=500, max_features="sqrt", class_weight=class_weight,
                                random_state=RANDOM_STATE, n_jobs=1)
    xgb = XGBClassifier(n_estimators=400, learning_rate=0.08, max_depth=3,
                        scale_pos_weight=positive_to_negative_ratio if class_weighting else 1.0,
                        eval_metric="logloss", random_state=RANDOM_STATE, n_jobs=1, verbosity=0)
    proposed = VotingClassifier(
        estimators=[
            ("rf", RandomForestClassifier(n_estimators=500, max_features="sqrt", class_weight=class_weight,
                                          random_state=RANDOM_STATE, n_jobs=1)),
            ("xgb", XGBClassifier(n_estimators=400, learning_rate=0.08, max_depth=3,
                                  scale_pos_weight=positive_to_negative_ratio if class_weighting else 1.0,
                                  eval_metric="logloss", random_state=RANDOM_STATE, n_jobs=1, verbosity=0)),
        ],
        voting="soft", n_jobs=1,
    )
    return {"Decision Tree": dt, "Random Forest": rf, "XGBoost": xgb, "Proposed Model": proposed}


def positive_class_probability(model: Any, X: np.ndarray) -> np.ndarray:
    """Return P(Yes Disease=1), without assuming probability-column order."""
    probs = np.asarray(model.predict_proba(X), dtype=float)
    classes = list(model.classes_)
    if 1 not in classes:
        raise ValueError("The fitted model does not contain positive class 1.")
    return probs[:, classes.index(1)]


def train_and_save(data_path: str | Path = DEFAULT_DATA_PATH,
                   bundle_path: str | Path = DEFAULT_BUNDLE_PATH) -> dict[str, Any]:
    """Run primary 80:20 experiment, save model bundle and reproducibility outputs."""
    X, y, target_mapping = load_dataset(data_path)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    save_dataset_audit(data_path, X, y)
    save_descriptive_figures(X, y)

    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )
    pipeline = fit_feature_pipeline(X_train_raw, y_train, X_test_raw,
                                    selection="union", balance_strategy="ros", use_fusion=True)
    save_ros_distribution_figure(y_train, pipeline["y_train_balanced"])
    models = make_models()
    predictions: dict[str, np.ndarray] = {}
    probabilities: dict[str, np.ndarray] = {}
    for name, model in models.items():
        model.fit(pipeline["X_train_fused"], pipeline["y_train_balanced"])
        predictions[name] = np.asarray(model.predict(pipeline["X_eval_fused"]), dtype=int)
        probabilities[name] = positive_class_probability(model, pipeline["X_eval_fused"])

    feature_scores = pd.DataFrame({
        "Feature": list(X_train_raw.columns),
        "ANOVA F-score": pipeline["anova_scores"],
        "MI score": pipeline["mi_scores"],
        "MI normalized": pipeline["mi_scores_normalized"],
        "Selected by ANOVA": [c in pipeline["anova_features"] for c in X_train_raw.columns],
        "Selected by MI": [c in pipeline["mi_features"] for c in X_train_raw.columns],
        "Selected by union": [c in pipeline["selected_features"] for c in X_train_raw.columns],
    })
    feature_scores.to_csv(RESULTS_DIR / "feature_selection_scores.csv", index=False)

    partition = pd.DataFrame([
        {"Partition": "Train", "Total Samples": len(y_train),
         "Positive (Yes)": int(np.sum(np.asarray(y_train) == 1)),
         "Negative (No)": int(np.sum(np.asarray(y_train) == 0))},
        {"Partition": "Test", "Total Samples": len(y_test),
         "Positive (Yes)": int(np.sum(np.asarray(y_test) == 1)),
         "Negative (No)": int(np.sum(np.asarray(y_test) == 0))},
    ])
    partition.to_csv(RESULTS_DIR / "dataset_partition.csv", index=False)

    bundle: dict[str, Any] = {
        "models": models, "predictions": predictions, "probabilities": probabilities,
        "y_train": np.asarray(y_train), "y_test": np.asarray(y_test),
        "X_train_raw": X_train_raw, "X_test_raw": X_test_raw, "pipeline": pipeline,
        "test_data": {
            "X_test_scaled": pipeline["X_eval_scaled"],
            "X_test_fused": pipeline["X_eval_fused"],
            "X_train_scaled": pipeline["X_train_scaled"],
            "X_train_fused": pipeline["X_train_fused"],
            "X_train_fused_unbalanced": pipeline["X_train_fused_unbalanced"],
            "y_test": np.asarray(y_test),
        },
        "feature_information": {
            "selected_features": pipeline["selected_features"],
            "feature_names": pipeline["feature_names"],
            "anova_features": pipeline["anova_features"],
            "mi_features": pipeline["mi_features"],
            "anova_scores": pipeline["anova_scores"],
            "mi_scores": pipeline["mi_scores"],
            "mi_scores_normalized": pipeline["mi_scores_normalized"],
        },
        "target_mapping": target_mapping, "data_path": str(data_path), "random_state": RANDOM_STATE,
    }
    output_path = Path(bundle_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, output_path)

    print("Primary experiment completed.")
    print(f"Training records: {len(y_train)} | Test records: {len(y_test)}")
    print(f"Selected features ({len(pipeline['selected_features'])}): {pipeline['selected_features']}")
    print(f"Fused feature count: {pipeline['X_train_fused'].shape[1]}")
    if len(pipeline["selected_features"]) == 8 and pipeline["X_train_fused"].shape[1] != 36:
        raise RuntimeError("Manuscript specifies 8 raw + 28 interaction = 36 features, but code produced a different count.")
    if len(pipeline["selected_features"]) != 8:
        print("WARNING: Dataset selected-feature count is not eight; compare Table 4 and verify the supplied CSV.")
    print(f"Saved fitted models and predictions to: {output_path}")
    return bundle


def load_or_train_bundle(bundle_path: str | Path = DEFAULT_BUNDLE_PATH,
                         data_path: str | Path = DEFAULT_DATA_PATH) -> dict[str, Any]:
    path = Path(bundle_path)
    if path.exists():
        return joblib.load(path)
    return train_and_save(data_path=data_path, bundle_path=bundle_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the manuscript's chronic-disease prediction framework.")
    parser.add_argument("--data", default=str(DEFAULT_DATA_PATH), help="Path to the Kaggle CSV dataset.")
    parser.add_argument("--output", default=str(DEFAULT_BUNDLE_PATH), help="Path for the saved model bundle.")
    args = parser.parse_args()
    train_and_save(data_path=args.data, bundle_path=args.output)


if __name__ == "__main__":
    main()
