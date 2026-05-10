import sqlite3
import json
from pathlib import Path
from typing import Any, Dict


def init_db(db_path: Path) -> None:
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            payload_json TEXT NOT NULL,
            predicted_label INTEGER NOT NULL,
            probabilities_json TEXT NOT NULL,
            model_version TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        """
    )
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS feedback (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            prediction_id INTEGER NOT NULL,
            actual_label INTEGER NOT NULL,
            is_mismatch INTEGER NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY(prediction_id) REFERENCES predictions(id)
        )
        """
    )
    conn.commit()
    conn.close()


def insert_prediction(
    db_path: Path,
    payload_json: str,
    predicted_label: int,
    probabilities_json: str,
    model_version: str,
) -> int:
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.execute(
        """
        INSERT INTO predictions(payload_json, predicted_label, probabilities_json, model_version)
        VALUES (?, ?, ?, ?)
        """,
        (payload_json, predicted_label, probabilities_json, model_version),
    )
    pred_id = cur.lastrowid
    conn.commit()
    conn.close()
    return int(pred_id)


def insert_feedback(db_path: Path, prediction_id: int, actual_label: int, is_mismatch: bool) -> None:
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.execute(
        """
        INSERT INTO feedback(prediction_id, actual_label, is_mismatch)
        VALUES (?, ?, ?)
        """,
        (prediction_id, actual_label, int(is_mismatch)),
    )
    conn.commit()
    conn.close()


def mismatch_count(db_path: Path) -> int:
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.execute("SELECT COUNT(*) FROM feedback WHERE is_mismatch = 1")
    result = cur.fetchone()
    conn.close()
    return int(result[0] if result else 0)


def feedback_count(db_path: Path) -> int:
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.execute("SELECT COUNT(*) FROM feedback")
    result = cur.fetchone()
    conn.close()
    return int(result[0] if result else 0)


def append_retraining_record(
    output_dir: Path,
    *,
    prediction_id: int,
    features: Dict[str, Any],
    actual_label: int,
    predicted_label: int,
    model_version: str,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / "feedback_records.jsonl"
    record = {
        "prediction_id": prediction_id,
        "features": features,
        "actual_label": actual_label,
        "predicted_label": predicted_label,
        "is_mismatch": int(predicted_label != actual_label),
        "model_version": model_version,
    }
    with output_file.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=True))
        f.write("\n")


def retraining_record_count(output_dir: Path) -> int:
    output_file = output_dir / "feedback_records.jsonl"
    if not output_file.exists():
        return 0
    with output_file.open("r", encoding="utf-8") as f:
        return sum(1 for line in f if line.strip())
