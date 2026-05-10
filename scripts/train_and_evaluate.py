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

from src.config import DATA_PATH, MODEL_DIR, REPORT_DIR, TRAINING_SAMPLE_CAP
from src.io_utils import ensure_dir, save_json
from src.ml_pipeline import (
    compute_scope_metrics,
    evaluate_model,
    get_feature_importance,
    leakage_checklist,
    prepare_split_xy,
    read_and_validate_data,
    split_dataset,
    train_models,
)


def save_feature_importance_chart(importance_map: dict[str, float], output: Path, title: str) -> None:
    series = pd.Series(importance_map, dtype=float).sort_values(ascending=True)
    plot_df = pd.DataFrame({"feature": series.index, "importance": series.values})
    plot_df["is_low_target"] = plot_df["feature"].isin(["num__Stroke", "num__CholCheck"])

    fig, axes = plt.subplots(1, 2, figsize=(14, 6), gridspec_kw={"width_ratios": [1.0, 1.8]})

    sns.boxplot(y=plot_df["importance"], ax=axes[0], color="#CFE8F3")
    sns.stripplot(
        y=plot_df["importance"],
        x=["all_features"] * len(plot_df),
        ax=axes[0],
        hue=plot_df["is_low_target"],
        dodge=False,
        jitter=0.15,
        palette={True: "#E76F51", False: "#2A9D8F"},
        size=4,
    )
    if axes[0].legend_ is not None:
        axes[0].legend_.remove()
    axes[0].set_title("Boxplot distribution of feature importance")
    axes[0].set_xlabel("")
    axes[0].set_ylabel("Importance")

    sns.scatterplot(
        data=plot_df,
        x="importance",
        y="feature",
        hue="is_low_target",
        palette={True: "#E76F51", False: "#264653"},
        ax=axes[1],
        s=55,
        legend=False,
    )
    axes[1].axvline(0.0, color="#999999", linestyle="--", linewidth=1)
    axes[1].set_title("Feature importance by feature (showing low values)")
    axes[1].set_xlabel("Importance")
    axes[1].set_ylabel("Feature")

    for row in plot_df[plot_df["is_low_target"]].itertuples():
        axes[1].annotate(
            row.feature.replace("num__", ""),
            (row.importance, row.feature),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            fontsize=9,
            color="#E76F51",
        )

    fig.suptitle(title)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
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
    X_train_cap, X_val, X_test = prepare_split_xy(bundle.X_train, bundle.X_val, bundle.X_test)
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
