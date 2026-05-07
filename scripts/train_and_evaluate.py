from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter
import sys

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import DATA_PATH, MODEL_DIR, REPORT_DIR
from src.io_utils import ensure_dir, save_json
from src.ml_pipeline import (
    compute_scope_metrics,
    evaluate_model,
    get_feature_importance,
    iqr_cap_outliers,
    leakage_checklist,
    read_and_validate_data,
    split_dataset,
    train_models,
)


TRAINING_SAMPLE_CAP = 30000


def save_feature_importance_chart(importance_map: dict[str, float], output: Path, title: str) -> None:
    top = dict(list(importance_map.items())[:12])
    series = pd.Series(top).sort_values(ascending=True)
    plt.figure(figsize=(10, 6))
    series.plot(kind="barh")
    plt.title(title)
    plt.xlabel("Importance")
    plt.tight_layout()
    ensure_dir(output.parent)
    plt.savefig(output)
    plt.close()


def main() -> None:
    ensure_dir(MODEL_DIR)
    ensure_dir(REPORT_DIR)
    df = read_and_validate_data(str(DATA_PATH))

    scope = compute_scope_metrics(df)
    scope["leakage_checklist"] = leakage_checklist()
    save_json(REPORT_DIR / "scope_and_metrics.json", scope)

    bundle = split_dataset(df)
    X_train_cap, X_val, X_test = iqr_cap_outliers(bundle.X_train, bundle.X_val, bundle.X_test)
    y_train_cap = bundle.y_train
    if len(X_train_cap) > TRAINING_SAMPLE_CAP:
        X_train_cap, _, y_train_cap, _ = train_test_split(
            X_train_cap,
            y_train_cap,
            train_size=TRAINING_SAMPLE_CAP,
            random_state=42,
            stratify=y_train_cap,
        )

    start = perf_counter()
    trained = train_models(X_train_cap, y_train_cap)
    elapsed = perf_counter() - start

    results = {"train_seconds_total": elapsed, "models": {}}
    best_name = None
    best_score = -1.0
    best_estimator = None

    for model_name, gs in trained.items():
        val_eval = evaluate_model(gs, X_val, bundle.y_val)
        test_eval = evaluate_model(gs, X_test, bundle.y_test)
        fi = get_feature_importance(model_name, gs.best_estimator_, X_test, bundle.y_test)
        save_feature_importance_chart(fi, REPORT_DIR / f"feature_importance_{model_name}.png", f"Feature importance - {model_name}")

        model_record = {
            "best_params": gs.best_params_,
            "cv_best_score_f1_macro": float(gs.best_score_),
            "validation": val_eval,
            "test": test_eval,
            "feature_importance": fi,
        }
        results["models"][model_name] = model_record

        if test_eval["f1_macro"] > best_score:
            best_score = test_eval["f1_macro"]
            best_name = model_name
            best_estimator = gs.best_estimator_

    if best_estimator is None or best_name is None:
        raise RuntimeError("No trained model available")

    joblib.dump(best_estimator, MODEL_DIR / "best_model.joblib")
    save_json(MODEL_DIR / "best_model_meta.json", {"model_name": best_name, "best_test_f1_macro": best_score})
    save_json(REPORT_DIR / "evaluation_results.json", results)

    comparison_rows = []
    for name, v in results["models"].items():
        comparison_rows.append(
            {
                "model": name,
                "accuracy_test": v["test"]["accuracy"],
                "f1_macro_test": v["test"]["f1_macro"],
                "f1_weighted_test": v["test"]["f1_weighted"],
            }
        )
    pd.DataFrame(comparison_rows).to_csv(REPORT_DIR / "model_comparison.csv", index=False)

    print(json.dumps({"best_model": best_name, "best_test_f1_macro": best_score}, ensure_ascii=False))


if __name__ == "__main__":
    main()
