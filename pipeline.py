"""
DeliveryIQ - File 1 of 4: pipeline.py
=====================================
Builds the leak-free preprocessing + classifier Pipeline.

Problem framing
---------------
- Target y:  `is_late` (1 = order arrived more than 30 minutes after checkout).
- Safe X:    only facts known AT CHECKOUT (distance, items, estimated prep, rain, peak hour)
             plus features derived from those same columns.
- Rejected:  `delivery_mins`  -> FUTURE LEAKAGE: `is_late` is literally `delivery_mins > 30`.
             `actual_prep_mins` -> FUTURE LEAKAGE: only known after the kitchen finishes.
             `order_id`        -> identifier, no predictive meaning (and would memorize rows).
"""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Raw columns a customer/operator can supply at checkout.
RAW_FEATURES = [
    "distance_km",
    "item_count",
    "estimated_prep_mins",
    "is_rainy",
    "is_peak_hour",
]
TARGET_COL = "is_late"

# Columns we deliberately never feed to the model (see module docstring).
REJECTED_COLUMNS = {
    "order_id": "identifier, no predictive meaning",
    "actual_prep_mins": "future leakage: only known after the kitchen finishes",
    "delivery_mins": "future leakage: is_late is defined as delivery_mins > 30",
}

# Assumed courier pace used for the derived feature (an assumption, not a measurement).
MINS_PER_KM = 2.0
DISTANCE_BANDS = [0, 3, 6, float("inf")]
DISTANCE_LABELS = ["short", "medium", "long"]

DERIVED_NUMERIC = ["estimated_total_mins"]
DERIVED_CATEGORICAL = ["distance_band"]

NUMERIC_FEATURES = RAW_FEATURES + DERIVED_NUMERIC
CATEGORICAL_FEATURES = DERIVED_CATEGORICAL
# Every column the fitted Pipeline expects (raw inputs + derived features).
SAFE_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def add_domain_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of df with checkout-safe derived features.

    - estimated_total_mins = estimated_prep_mins + 2 * distance_km  (kitchen time + travel time)
    - distance_band: short (<=3 km), medium (3-6 km), long (>6 km)
    Both use only checkout-time columns and fixed rules, so nothing is learned from the data here.
    """
    out = df.copy()
    out["estimated_total_mins"] = out["estimated_prep_mins"] + MINS_PER_KM * out["distance_km"]
    out["distance_band"] = pd.cut(
        out["distance_km"], bins=DISTANCE_BANDS, labels=DISTANCE_LABELS, right=True
    ).astype(object)
    return out


def build_pipeline(classifier=None) -> Pipeline:
    """Wrap imputation, scaling, one-hot encoding and a classifier in one leak-free Pipeline.

    Every transformer is fitted on training rows only, because the Pipeline is fitted
    with `.fit(X_train, y_train)` after the split.
    """
    if classifier is None:
        classifier = LogisticRegression(max_iter=1000)

    numeric_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    preprocessor = ColumnTransformer([
        ("num", numeric_pipe, NUMERIC_FEATURES),
        ("cat", categorical_pipe, CATEGORICAL_FEATURES),
    ])
    return Pipeline([
        ("prep", preprocessor),
        ("model", classifier),
    ])
