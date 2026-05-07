# API Contract

## POST `/predict`
- Request: 21 numeric features (same as training features).
- Response:
  - `prediction_id`: integer
  - `predicted_label`: 0/1/2
  - `probabilities`: object with keys `0`, `1`, `2`
  - `label_text`: human-readable label

## POST `/feedback`
- Request:
  - `prediction_id`: integer (from `/predict`)
  - `actual_label`: integer in `[0,1,2]`
- Response:
  - `saved`: boolean
  - `is_mismatch`: boolean
  - `mismatch_count`: integer
  - `retrain_ready`: boolean (`true` when mismatch count >= threshold)
