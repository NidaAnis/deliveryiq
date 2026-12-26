"""
DeliveryIQ - File 3 of 4: predict.py
====================================
Run from this folder (after train.py):
  python predict.py

Loads `artifacts/deliveryiq_v1.joblib` with joblib.load(), validates every order with
Pydantic BEFORE calling `.predict_proba()`, and scores `data/new_orders.csv`.
"""

import json
import logging
from pathlib import Path

import joblib
import pandas as pd
from pydantic import BaseModel, Field, ValidationError

from pipeline import RAW_FEATURES, SAFE_FEATURES, add_domain_features

ROOT = Path(__file__).resolve().parent
ARTIFACT_PATH = ROOT / "artifacts" / "deliveryiq_v1.joblib"
METADATA_PATH = ROOT / "artifacts" / "metadata.json"
NEW_ORDERS_PATH = ROOT / "data" / "new_orders.csv"
FALLBACK_THRESHOLD = 0.40  # used only if metadata.json is missing

logger = logging.getLogger("deliveryiq")


class OrderInput(BaseModel):
    """Schema enforced before any order reaches the ML pipeline."""
    distance_km: float = Field(..., gt=0, le=50)
    item_count: int = Field(..., ge=1, le=50)
    estimated_prep_mins: float = Field(..., ge=1, le=120)
    is_rainy: int = Field(..., ge=0, le=1)
    is_peak_hour: int = Field(..., ge=0, le=1)


def load_metadata() -> dict:
    """Read the training summary saved next to the model (empty dict if absent)."""
    if METADATA_PATH.exists():
        return json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    return {}


def default_threshold() -> float:
    """The cutoff chosen on validation data during training."""
    return float(load_metadata().get("cutoff", FALLBACK_THRESHOLD))


def out_of_range_note(order: dict) -> str:
    """Flag valid orders that lie outside what the model saw in training (it extrapolates there)."""
    ranges = load_metadata().get("training_ranges", {})
    outside = [
        f"{col}={order[col]:g} (trained on {lo:g}-{hi:g})"
        for col, (lo, hi) in ranges.items()
        if col in order and not lo <= order[col] <= hi
    ]
    return "Outside training range: " + "; ".join(outside) if outside else ""


def score_order(raw_order: dict, threshold: float | None = None, model=None) -> dict:
    """Validate one checkout order with Pydantic and return late probability + warning flag.

    Raises pydantic.ValidationError for bad input, before the model is ever called.
    """
    valid = OrderInput(**raw_order)
    if threshold is None:
        threshold = default_threshold()
    pipe = model if model is not None else joblib.load(ARTIFACT_PATH)
    row_df = add_domain_features(pd.DataFrame([valid.model_dump()]))
    prob_late = float(pipe.predict_proba(row_df[SAFE_FEATURES])[0, 1])
    return {
        "prob_late": round(prob_late, 3),
        "warn_late": prob_late >= threshold,
        "note": out_of_range_note(valid.model_dump()),
    }


def score_csv(csv_source, threshold: float | None = None) -> pd.DataFrame:
    """Batch-score a CSV (path or uploaded file), rejecting invalid rows cleanly.

    Raises ValueError if the file lacks a required column. Bad rows never crash the batch:
    they come back with status "REJECTED: ..." and are logged for ops monitoring.
    """
    df = pd.read_csv(csv_source)
    missing = [c for c in RAW_FEATURES if c not in df.columns]
    if missing:
        raise ValueError(f"CSV is missing required column(s): {', '.join(missing)}")

    pipe = joblib.load(ARTIFACT_PATH)
    results = []
    for idx, row in df.iterrows():
        record = row.to_dict()
        try:
            scored = score_order(record, threshold=threshold, model=pipe)
            results.append({**record, **scored, "status": "OK"})
        except ValidationError as err:
            first = err.errors()[0]
            reason = f"{first['loc'][0]}: {first['msg']}" if first["loc"] else first["msg"]
            # CSV line number = data index + 2 (header is line 1).
            logger.warning("Rejected CSV line %d: %s | row=%s", idx + 2, reason, record)
            results.append({
                **record, "prob_late": None, "warn_late": False, "note": "",
                "status": f"REJECTED: {reason}",
            })
    return pd.DataFrame(results)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    if not ARTIFACT_PATH.exists():
        raise FileNotFoundError("Run `python train.py` first.")
    scored_df = score_csv(NEW_ORDERS_PATH)
    print(f"=== Batch Inference Results (data/new_orders.csv, cutoff {default_threshold():.2f}) ===")
    print(scored_df.to_string(index=False))
