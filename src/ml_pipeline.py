from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.compose import ColumnTransformer
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.config import (
    CV_SPLITS,
    DROPPED_FEATURES,
    GRID_N_JOBS,
    RANDOM_STATE,
    TARGET_COLUMN,
    TEST_SIZE,
    USE_IQR_CAP_OUTLIERS,
    VALIDATION_SIZE,
)


@dataclass
class DatasetBundle:
    X_train: pd.DataFrame
    X_val: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_val: pd.Series
    y_test: pd.Series
    feature_names: List[str]


def read_and_validate_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"Missing target column: {TARGET_COLUMN}")
    columns_to_drop = [col for col in DROPPED_FEATURES if col in df.columns]
    if columns_to_drop:
        df = df.drop(columns=columns_to_drop)
    return df


def compute_scope_metrics(df: pd.DataFrame) -> Dict:
    target = df[TARGET_COLUMN].astype(int)
    class_dist = target.value_counts(normalize=True).sort_index().to_dict()
    missing = df.isna().sum().to_dict()
    numeric_cols = [c for c in df.columns if c != TARGET_COLUMN]
    return {
        "num_rows": int(df.shape[0]),
        "num_features": int(df.shape[1] - 1),
        "target_classes": sorted(target.unique().tolist()),
        "class_distribution": {str(k): float(v) for k, v in class_dist.items()},
        "missing_by_column": {k: int(v) for k, v in missing.items()},
        "numeric_feature_count": len(numeric_cols),
    }


def leakage_checklist() -> List[str]:
    return [
        "Split train/validation/test before fitting preprocessing.",
        "Fit StandardScaler only on train split.",
        "Apply SMOTE only on train split, never on validation/test.",
        "Run grid-search using CV on train split only.",
        "Use untouched test split exactly once for final evaluation.",
        "Persist scaler/model artifacts from train pipeline and reuse at inference.",
    ]


def split_dataset(df: pd.DataFrame) -> DatasetBundle:
    X = df.drop(columns=[TARGET_COLUMN]).copy()
    y = df[TARGET_COLUMN].astype(int)
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    val_ratio = VALIDATION_SIZE / (1 - TEST_SIZE)
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val,
        y_train_val,
        test_size=val_ratio,
        random_state=RANDOM_STATE,
        stratify=y_train_val,
    )
    return DatasetBundle(
        X_train=X_train,
        X_val=X_val,
        X_test=X_test,
        y_train=y_train,
        y_val=y_val,
        y_test=y_test,
        feature_names=list(X.columns),
    )


def iqr_cap_outliers(train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    q1 = train.quantile(0.25)
    q3 = train.quantile(0.75)
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    return train.clip(lower=lower, upper=upper, axis=1), val, test


def prepare_split_xy(
    train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return (train, val, test); optionally IQR-clip train only (see USE_IQR_CAP_OUTLIERS)."""
    if USE_IQR_CAP_OUTLIERS:
        return iqr_cap_outliers(train, val, test)
    return train, val, test


def build_preprocessors(feature_names: List[str]) -> Dict[str, ColumnTransformer]:
    scaler = StandardScaler()
    base = ColumnTransformer(
        transformers=[("num", scaler, feature_names)],
        remainder="drop",
    )
    return {"scaler": base}


def build_smote_strategy(y: pd.Series) -> dict[int, int]:
    """
    Reduce synthetic sampling intensity for heavily imbalanced classes.
    Class 1 is raised to 20% of majority class and class 2 to 60%.
    """
    counts = y.value_counts().sort_index().to_dict()
    if not counts:
        return {}
    majority = max(counts.values())
    target_ratio_by_class = {1: 0.20, 2: 0.60}
    strategy: dict[int, int] = {}
    for cls, ratio in target_ratio_by_class.items():
        current = int(counts.get(cls, 0))
        target = int(majority * ratio)
        if target > current:
            strategy[int(cls)] = target
    return strategy


def train_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> Dict:
    cv = StratifiedKFold(n_splits=CV_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    models = {
        "decision_tree": (
            DecisionTreeClassifier(random_state=RANDOM_STATE, class_weight="balanced"),
            {
                "model__criterion": ["gini", "entropy"],
                "model__max_depth": [5, 8, 10, 12],
                "model__min_samples_split": [2, 20],
                "model__min_samples_leaf": [1],
            },
        ),
        "naive_bayes": (
            GaussianNB(),
            {"model__var_smoothing": [1e-9, 1e-7]},
        ),
        "random_forest": (
            RandomForestClassifier(random_state=RANDOM_STATE, class_weight="balanced", n_jobs=GRID_N_JOBS),
            {
                "model__n_estimators": [200, 400],
                "model__max_depth": [8, 12, None],
                "model__min_samples_split": [2, 10],
                "model__min_samples_leaf": [1, 2],
            },
        ),
    }

    preprocess = build_preprocessors(list(X_train.columns))["scaler"]
    trained = {}
    for name, (estimator, grid) in models.items():
        X_fit = X_train
        y_fit = y_train

        smote_strategy = build_smote_strategy(y_fit)
        if smote_strategy:
            smote = SMOTE(random_state=RANDOM_STATE, sampling_strategy=smote_strategy)
            X_balanced, y_balanced = smote.fit_resample(X_fit, y_fit)
        else:
            X_balanced, y_balanced = X_fit, y_fit
        pipe = Pipeline(
            steps=[
                ("preprocess", preprocess),
                ("model", estimator),
            ]
        )
        gs = GridSearchCV(
            estimator=pipe,
            param_grid=grid,
            scoring="f1_macro",
            cv=cv,
            n_jobs=GRID_N_JOBS,
            verbose=1,
        )
        print(f"Training model: {name}", flush=True)
        gs.fit(X_balanced, y_balanced)
        trained[name] = gs
    return trained


def evaluate_model(model: GridSearchCV, X: pd.DataFrame, y: pd.Series) -> Dict:
    y_pred = model.predict(X)
    return {
        "accuracy": float(accuracy_score(y, y_pred)),
        "f1_macro": float(f1_score(y, y_pred, average="macro")),
        "f1_weighted": float(f1_score(y, y_pred, average="weighted")),
        "classification_report": classification_report(y, y_pred, output_dict=True),
        "confusion_matrix": confusion_matrix(y, y_pred).tolist(),
    }


def get_feature_importance(model_name: str, best_estimator: Pipeline, X_test: pd.DataFrame, y_test: pd.Series) -> Dict[str, float]:
    transformed_features = best_estimator.named_steps["preprocess"].get_feature_names_out().tolist()
    learner = best_estimator.named_steps["model"]

    if model_name == "decision_tree":
        importances = learner.feature_importances_
    elif model_name == "naive_bayes":
        importances = np.abs(learner.theta_).mean(axis=0)
    elif model_name == "random_forest":
        importances = learner.feature_importances_
    else:
        result = permutation_importance(best_estimator, X_test, y_test, n_repeats=5, random_state=RANDOM_STATE, n_jobs=-1)
        importances = result.importances_mean

    pairs = sorted(zip(transformed_features, importances), key=lambda x: x[1], reverse=True)
    return {k: float(v) for k, v in pairs}
