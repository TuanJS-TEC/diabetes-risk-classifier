from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from src.config import MODEL_DIR, RUNTIME_DIR
from src.feedback_store import init_db, insert_feedback, insert_prediction, mismatch_count
from src.schemas import FeedbackPayload, PredictPayload


MODEL_PATH = MODEL_DIR / "best_model.joblib"
MODEL_META_PATH = MODEL_DIR / "best_model_meta.json"
DB_PATH = RUNTIME_DIR / "feedback.sqlite3"
RETRAIN_THRESHOLD = 500

app = FastAPI(title="Diabetes Prediction System")
app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")


def load_model():
    if not MODEL_PATH.exists():
        raise RuntimeError("Model artifact not found. Run training first.")
    model = joblib.load(MODEL_PATH)
    model_meta = {"model_name": "unknown"}
    if MODEL_META_PATH.exists():
        model_meta = json.loads(MODEL_META_PATH.read_text(encoding="utf-8"))
    return model, model_meta


@app.on_event("startup")
def startup_event() -> None:
    RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
    init_db(DB_PATH)


@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


@app.post("/predict")
def predict(payload: PredictPayload):
    try:
        model, model_meta = load_model()
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    row = pd.DataFrame([payload.dict()])
    probabilities = model.predict_proba(row)[0]
    pred = int(np.argmax(probabilities))
    probs_map = {str(i): float(p) for i, p in enumerate(probabilities)}
    pred_id = insert_prediction(
        DB_PATH,
        payload_json=row.to_json(orient="records"),
        predicted_label=pred,
        probabilities_json=json.dumps(probs_map),
        model_version=model_meta.get("model_name", "unknown"),
    )
    return {
        "prediction_id": pred_id,
        "predicted_label": pred,
        "probabilities": probs_map,
        "label_text": {
            "0": "Khong mac tieu duong/Thai ky",
            "1": "Tien tieu duong",
            "2": "Tieu duong",
        }[str(pred)],
    }


@app.post("/feedback")
def feedback(payload: FeedbackPayload):
    # Validate prediction exists
    from sqlite3 import connect

    conn = connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("SELECT predicted_label FROM predictions WHERE id = ?", (payload.prediction_id,))
    result = cur.fetchone()
    conn.close()
    if result is None:
        raise HTTPException(status_code=404, detail="prediction_id not found")
    predicted = int(result[0])
    mismatch = predicted != payload.actual_label
    insert_feedback(DB_PATH, payload.prediction_id, payload.actual_label, mismatch)
    total_mismatch = mismatch_count(DB_PATH)
    return {
        "saved": True,
        "is_mismatch": mismatch,
        "mismatch_count": total_mismatch,
        "retrain_ready": total_mismatch >= RETRAIN_THRESHOLD,
    }


@app.get("/health")
def health():
    return {"status": "ok"}
