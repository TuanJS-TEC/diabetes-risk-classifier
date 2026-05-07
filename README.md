# Diabetes Classification System (BRFSS 2015)

Implementation for the full roadmap:
- Scope + metrics + leakage checklist
- Preprocessing pipeline (imbalance, outlier handling, normalization)
- Training and tuning 3 models (Decision Tree, Naive Bayes, SVM)
- Final evaluation and feature-importance charts
- Web app for prediction and feedback
- Continuous improvement loop with retraining trigger

## Setup

```bash
/opt/homebrew/bin/python3.12 -m venv .venv312
.venv312/bin/python -m pip install -r requirements.txt
```

## Train and Evaluate

```bash
.venv312/bin/python scripts/train_and_evaluate.py
```

Generated outputs:
- `artifacts/reports/scope_and_metrics.json`
- `artifacts/reports/evaluation_results.json`
- `artifacts/reports/model_comparison.csv`
- `artifacts/reports/feature_importance_*.png`
- `artifacts/models/best_model.joblib`
- `artifacts/models/best_model_meta.json`

## Run Web App

```bash
.venv312/bin/uvicorn app:app --reload
```

Then open `http://127.0.0.1:8000`.

## Feedback + Retraining

Feedback is written to `data_runtime/feedback.sqlite3`.

Retrain command:
```bash
.venv312/bin/python scripts/retrain_from_feedback.py
```

Retraining status/results are saved under `artifacts/reports`.
