from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter
import sys

import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import CV_SPLITS, DATA_PATH, GRID_N_JOBS, RANDOM_STATE, REPORT_DIR, TRAINING_SAMPLE_CAP
from src.io_utils import ensure_dir, save_json
from src.ml_pipeline import (
    build_preprocessors,
    evaluate_model,
    prepare_split_xy,
    read_and_validate_data,
    split_dataset,
)


def build_model_space(use_imbalance_handling: bool) -> dict[str, tuple[object, dict[str, list[object]]]]:
    dt_class_weight = "balanced" if use_imbalance_handling else None
    rf_class_weight = "balanced" if use_imbalance_handling else None

    return {
        "decision_tree": (
            DecisionTreeClassifier(random_state=RANDOM_STATE, class_weight=dt_class_weight),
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
            RandomForestClassifier(random_state=RANDOM_STATE, class_weight=rf_class_weight, n_jobs=GRID_N_JOBS),
            {
                "model__n_estimators": [200, 400],
                "model__max_depth": [8, 12, None],
                "model__min_samples_split": [2, 10],
                "model__min_samples_leaf": [1, 2],
            },
        ),
    }


def maybe_resample(
    X_fit: pd.DataFrame,
    y_fit: pd.Series,
    use_imbalance_handling: bool,
) -> tuple[pd.DataFrame, pd.Series]:
    if not use_imbalance_handling:
        return X_fit, y_fit
    smote = SMOTE(random_state=RANDOM_STATE)
    return smote.fit_resample(X_fit, y_fit)


def run_mode(
    mode_name: str,
    use_imbalance_handling: bool,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> list[dict[str, object]]:
    cv = StratifiedKFold(n_splits=CV_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    preprocess = build_preprocessors(list(X_train.columns))["scaler"]
    model_space = build_model_space(use_imbalance_handling)
    rows: list[dict[str, object]] = []

    for model_name, (estimator, grid) in model_space.items():
        X_fit = X_train
        y_fit = y_train

        X_train_final, y_train_final = maybe_resample(X_fit, y_fit, use_imbalance_handling)
        pipe = Pipeline(
            steps=[
                ("preprocess", preprocess),
                ("model", estimator),
            ]
        )

        start = perf_counter()
        gs = GridSearchCV(
            estimator=pipe,
            param_grid=grid,
            scoring="f1_macro",
            cv=cv,
            n_jobs=GRID_N_JOBS,
            verbose=1,
        )
        print(f"[{mode_name}] Training model: {model_name}", flush=True)
        gs.fit(X_train_final, y_train_final)
        train_seconds = perf_counter() - start

        test_eval = evaluate_model(gs, X_test, y_test)
        class_1_report = test_eval["classification_report"].get("1", {})
        recall_class_1 = float(class_1_report.get("recall", 0.0))

        rows.append(
            {
                "mode": mode_name,
                "model": model_name,
                "cv_best_f1_macro": float(gs.best_score_),
                "accuracy_test": float(test_eval["accuracy"]),
                "f1_macro_test": float(test_eval["f1_macro"]),
                "recall_class_1_test": recall_class_1,
                "confusion_matrix_test": test_eval["confusion_matrix"],
                "train_seconds": train_seconds,
                "best_params": gs.best_params_,
            }
        )

    return rows


def main() -> None:
    ensure_dir(REPORT_DIR)
    df = read_and_validate_data(str(DATA_PATH))
    bundle = split_dataset(df)
    X_train_cap, _, X_test = prepare_split_xy(bundle.X_train, bundle.X_val, bundle.X_test)
    y_train_cap = bundle.y_train

    if len(X_train_cap) > TRAINING_SAMPLE_CAP:
        X_train_cap, _, y_train_cap, _ = train_test_split(
            X_train_cap,
            y_train_cap,
            train_size=TRAINING_SAMPLE_CAP,
            random_state=RANDOM_STATE,
            stratify=y_train_cap,
        )

    all_rows: list[dict[str, object]] = []
    all_rows.extend(
        run_mode(
            mode_name="without_imbalance_handling",
            use_imbalance_handling=False,
            X_train=X_train_cap,
            y_train=y_train_cap,
            X_test=X_test,
            y_test=bundle.y_test,
        )
    )
    all_rows.extend(
        run_mode(
            mode_name="with_imbalance_handling",
            use_imbalance_handling=True,
            X_train=X_train_cap,
            y_train=y_train_cap,
            X_test=X_test,
            y_test=bundle.y_test,
        )
    )

    csv_path = REPORT_DIR / "imbalance_benchmark_metrics.csv"
    json_path = REPORT_DIR / "imbalance_benchmark_full.json"
    markdown_path = REPORT_DIR / "imbalance_benchmark_summary.md"

    df_out = pd.DataFrame(all_rows)
    df_out_for_csv = df_out.copy()
    df_out_for_csv["confusion_matrix_test"] = df_out_for_csv["confusion_matrix_test"].apply(
        lambda x: json.dumps(x, ensure_ascii=False)
    )
    df_out_for_csv = df_out_for_csv[
        [
            "mode",
            "model",
            "accuracy_test",
            "f1_macro_test",
            "recall_class_1_test",
            "cv_best_f1_macro",
            "train_seconds",
            "confusion_matrix_test",
        ]
    ]
    df_out_for_csv.to_csv(csv_path, index=False)

    save_json(json_path, {"rows": all_rows})

    scalar_cols = ["accuracy_test", "f1_macro_test", "recall_class_1_test"]
    pivot_tables = []
    for metric in scalar_cols:
        pivot = df_out.pivot(index="model", columns="mode", values=metric).reset_index()
        pivot_tables.append((metric, pivot))

    def df_to_markdown_table(df_md: pd.DataFrame) -> str:
        headers = [str(col) for col in df_md.columns.tolist()]
        rows = [[str(v) for v in row] for row in df_md.values.tolist()]
        header_line = "| " + " | ".join(headers) + " |"
        sep_line = "| " + " | ".join(["---"] * len(headers)) + " |"
        row_lines = ["| " + " | ".join(row) + " |" for row in rows]
        return "\n".join([header_line, sep_line] + row_lines)

    lines: list[str] = ["# Imbalance Benchmark Summary", ""]
    for metric, pivot in pivot_tables:
        lines.append(f"## {metric}")
        lines.append(df_to_markdown_table(pivot))
        lines.append("")

    lines.append("## confusion_matrix_test")
    for row in all_rows:
        lines.append(f"- mode={row['mode']}, model={row['model']}: `{row['confusion_matrix_test']}`")
    lines.append("")
    markdown_path.write_text("\n".join(lines), encoding="utf-8")

    print(
        json.dumps(
            {
                "csv": str(csv_path),
                "json": str(json_path),
                "summary_md": str(markdown_path),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
