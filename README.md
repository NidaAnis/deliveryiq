# DeliveryIQ: QuickBite Late-Delivery Warning App

A small end-to-end ML project: a leakage-safe scikit-learn pipeline, model comparison, a saved model, and a Streamlit app that scores a single order or a whole CSV.
Predicts whether an order will arrive **more than 30 minutes late**, using only information available at checkout. (Assignment 3, Track A.)

## Files
| File | Purpose |
|---|---|
| `pipeline.py` | Safe features, derived features (`estimated_total_mins`, `distance_band`), `ColumnTransformer` + `Pipeline` |
| `train.py` | 60/20/20 stratified split, baseline vs 3 models, cutoff choice, sealed-test check, saves the model |
| `predict.py` | Loads the saved model, validates input with Pydantic, scores one order or a CSV |
| `app.py` | Streamlit UI: single order, batch CSV upload, Model Card tab |
| `MODEL_CARD.md` | Intended use, metrics, cutoff, fairness, limits, when not to use ML |
| `tests/` | 23 pytest tests (leakage, reproducibility, validation, batch scoring) |
| `data/` | `delivery_orders.csv` (training), `new_orders.csv` (sample), `new_orders_with_errors.csv` (shows rejected rows) |

## Setup
```bash
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Run (from this folder, in this order)
```bash
python train.py                  # trains, prints the scoreboard, saves artifacts/
python predict.py                # scores data/new_orders.csv from the saved model
python -m pytest -q              # 23 tests
streamlit run app.py             # opens http://localhost:8501
```
`artifacts/` (model + metadata) is created by `train.py` and is not committed, so run `train.py` first on a fresh clone.

## Results (sealed test set, cutoff 0.40)
Winner: LogisticRegression. Precision 0.71, recall 0.71, F1 0.71 (TN 51, FP 2, FN 2, TP 5). Details and caveats are in `MODEL_CARD.md`.
Only 7 late orders per split, so these numbers are rough.

## Input checks
Orders are rejected **before** the model runs if distance is not in (0, 50] km, items are outside 1-50, prep is outside 1-120 min, or the rain/peak flags are not 0 or 1.
In batch mode a bad row is marked `REJECTED: <reason>` and logged, and the other rows are still scored.
