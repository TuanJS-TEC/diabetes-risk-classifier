from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import DATA_PATH, FEEDBACK_EXPORT_DIR, REPORT_DIR
from src.io_utils import save_json
from src.ml_pipeline import (
    evaluate_model,
    prepare_split_xy,
    read_and_validate_data,
    split_dataset,
    train_models,
)


THRESHOLD = 20000


def load_feedback_dataset() -> pd.DataFrame:
    feedback_file = FEEDBACK_EXPORT_DIR / "feedback_records.jsonl"
    if not feedback_file.exists():
        return pd.DataFrame()

    records = []
    with feedback_file.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            features = row.get("features", {})
            features["Diabetes_012"] = int(row["actual_label"])
            records.append(features)

    if not records:
        return pd.DataFrame()
    return pd.DataFrame(records)


def main() -> None:
    base_df = read_and_validate_data(str(DATA_PATH))
    feedback_df = load_feedback_dataset()
    if feedback_df.empty or len(feedback_df) < THRESHOLD:
        save_json(
            REPORT_DIR / "retrain_status.json",
            {
                "retrained": False,
                "reason": "not enough feedback samples",
                "current_feedback_count": int(len(feedback_df)),
                "required_feedback_count": THRESHOLD,
            },
        )
        print("Not enough feedback samples for retraining.")
        return

    merged = pd.concat([base_df, feedback_df], ignore_index=True)
    bundle = split_dataset(merged)
    X_train_cap, X_val, X_test = prepare_split_xy(bundle.X_train, bundle.X_val, bundle.X_test)
    trained = train_models(X_train_cap, bundle.y_train)

    model_scores = {}
    for name, gs in trained.items():
        model_scores[name] = {
            "validation": evaluate_model(gs, X_val, bundle.y_val),
            "test": evaluate_model(gs, X_test, bundle.y_test),
            "best_params": gs.best_params_,
        }

    save_json(REPORT_DIR / "retrain_results.json", model_scores)
    save_json(
        REPORT_DIR / "retrain_status.json",
        {"retrained": True, "samples_used": int(len(feedback_df))},
    )
    print("Retraining completed.")


if __name__ == "__main__":
    main()
