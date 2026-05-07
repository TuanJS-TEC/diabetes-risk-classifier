from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import DATA_PATH, REPORT_DIR, RUNTIME_DIR
from src.io_utils import save_json
from src.ml_pipeline import (
    evaluate_model,
    iqr_cap_outliers,
    read_and_validate_data,
    split_dataset,
    train_models,
)


DB_PATH = RUNTIME_DIR / "feedback.sqlite3"
THRESHOLD = 500


def load_error_dataset() -> pd.DataFrame:
    if not DB_PATH.exists():
        return pd.DataFrame()
    conn = sqlite3.connect(DB_PATH)
    query = """
        SELECT p.payload_json, f.actual_label
        FROM feedback f
        JOIN predictions p ON p.id = f.prediction_id
        WHERE f.is_mismatch = 1
    """
    rows = pd.read_sql_query(query, conn)
    conn.close()
    if rows.empty:
        return rows
    payload_df = rows["payload_json"].apply(lambda s: pd.DataFrame(json.loads(s))[0:1].iloc[0]).apply(pd.Series)
    payload_df["Diabetes_012"] = rows["actual_label"].astype(int)
    return payload_df


def main() -> None:
    base_df = read_and_validate_data(str(DATA_PATH))
    error_df = load_error_dataset()
    if error_df.empty or len(error_df) < THRESHOLD:
        save_json(REPORT_DIR / "retrain_status.json", {"retrained": False, "reason": "not enough mismatch samples", "current_mismatch_count": int(len(error_df))})
        print("Not enough mismatch samples for retraining.")
        return

    merged = pd.concat([base_df, error_df], ignore_index=True)
    bundle = split_dataset(merged)
    X_train_cap, X_val, X_test = iqr_cap_outliers(bundle.X_train, bundle.X_val, bundle.X_test)
    trained = train_models(X_train_cap, bundle.y_train)

    model_scores = {}
    for name, gs in trained.items():
        model_scores[name] = {
            "validation": evaluate_model(gs, X_val, bundle.y_val),
            "test": evaluate_model(gs, X_test, bundle.y_test),
            "best_params": gs.best_params_,
        }

    save_json(REPORT_DIR / "retrain_results.json", model_scores)
    save_json(REPORT_DIR / "retrain_status.json", {"retrained": True, "samples_used": int(len(error_df))})
    print("Retraining completed.")


if __name__ == "__main__":
    main()
