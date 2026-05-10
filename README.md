# Diabetes Classification System (BRFSS 2015)

- Scope + metrics + leakage checklist
- Preprocessing (imbalance handling, normalization) and model training
- Training / evaluation / artifacts via **Jupyter notebooks** under `notebooks/`
- Web app for prediction and feedback
- Optional retraining from collected feedback (notebook)

## Layout

| Path | Role |
|------|------|
| `src/config.py` | Shared paths & constants (dataset, `artifacts/`, runtime dirs) |
| `src/schemas.py` | Pydantic payloads for the API |
| `src/feedback_store.py` | SQLite + JSONL for predictions / feedback |
| `notebooks/ml_pipeline.py` | ML helpers (load data, split, `train_models`, `evaluate_model`, …) |
| `notebooks/helpers/` | `io_utils`, `report_charts` for notebooks |
| `app.py` | FastAPI web app (loads `artifacts/models/best_model.joblib`) |

## Setup

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

## Train, evaluate, save model & reports

Run the notebooks in order (or at minimum `05_evaluate_and_artifacts.ipynb` for a full train + export):

1. `01_read_and_validate_data.ipynb`
2. `02_split_dataset.ipynb`
3. `03_prepare_split_xy.ipynb` (optional sanity check after split)
4. `04_train_models.ipynb` (per-model cells) **or** rely on `train_models` inside `05`
5. `05_evaluate_and_artifacts.ipynb` — writes `evaluation_results.json`, `model_comparison.csv`, feature-importance PNGs, `best_model.joblib`, `best_model_meta.json`

Outputs (unchanged paths):

- `artifacts/reports/scope_and_metrics.json`
- `artifacts/reports/evaluation_results.json`
- `artifacts/reports/model_comparison.csv`
- `artifacts/reports/feature_importance_*.png`
- `artifacts/models/best_model.joblib`
- `artifacts/models/best_model_meta.json`

## Run Web App

```bash
.venv/bin/uvicorn app:app --reload
```

Open `http://127.0.0.1:8000`.

## Feedback + retraining

Feedback is stored in `data_runtime/feedback.sqlite3` and exported JSONL under `data_runtime/retraining_feedback/`.

When you have enough samples, open and run `notebooks/06_retrain_from_feedback.ipynb` (threshold `20000` in the notebook). To refresh the production artifact, pick the best estimator and save with `joblib` to `artifacts/models/` or complete the export steps from `05_evaluate_and_artifacts.ipynb` on your merged dataset.
