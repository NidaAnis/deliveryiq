"""
DeliveryIQ - File 2 of 4: train.py
==================================
Run from this folder:
  python train.py

What it does (in order):
 1. Stratified 60 / 20 / 20 split with random_state=42, BEFORE anything is fitted.
 2. Tunes each model family with GridSearchCV on the TRAINING rows only.
 3. Compares a Dummy baseline against 3 real models on the exact same validation rows.
 4. Picks the winner by validation PR-AUC (threshold-free), then picks the cutoff on validation.
 5. Scores the sealed test set ONCE, prints error analysis, saves the Pipeline + metadata.
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.tree import DecisionTreeClassifier

from pipeline import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    RAW_FEATURES,
    REJECTED_COLUMNS,
    SAFE_FEATURES,
    TARGET_COL,
    add_domain_features,
    build_pipeline,
)

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "delivery_orders.csv"
ARTIFACT_PATH = ROOT / "artifacts" / "deliveryiq_v1.joblib"
METADATA_PATH = ROOT / "artifacts" / "metadata.json"
ERRORS_PATH = ROOT / "artifacts" / "error_analysis.csv"

RANDOM_STATE = 42
# A missed late order (FN) is worse than an unneeded warning (FP), so the cutoff is chosen
# with F2, which weights recall twice as much as precision.
CUTOFF_BETA = 2.0
CUTOFF_GRID = np.round(np.arange(0.05, 0.91, 0.05), 2)


def split_data(orders: pd.DataFrame):
    """Stratified 60/20/20 split. The test rows stay sealed until every choice is locked."""
    X, y = orders[SAFE_FEATURES], orders[TARGET_COL]
    X_pool, X_test, y_pool, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_pool, y_pool, test_size=0.25, random_state=RANDOM_STATE, stratify=y_pool
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


def candidate_searches() -> list[tuple[str, object, dict]]:
    """Model families with small hyperparameter grids (searched on training rows only)."""
    return [
        ("DummyClassifier", DummyClassifier(strategy="most_frequent"), {}),
        (
            "LogisticRegression",
            LogisticRegression(max_iter=1000),
            {"model__class_weight": [None, "balanced"]},
        ),
        (
            "DecisionTree",
            DecisionTreeClassifier(random_state=RANDOM_STATE),
            {"model__max_depth": [2, 3, 4, 5]},
        ),
        (
            "RandomForest",
            RandomForestClassifier(random_state=RANDOM_STATE),
            {"model__n_estimators": [100, 200], "model__max_depth": [3, 5]},
        ),
    ]


def fit_candidate(clf, grid: dict, X_train, y_train):
    """Fit one candidate. Tuned families use GridSearchCV scored by PR-AUC (training rows only)."""
    pipe = build_pipeline(clf)
    if not grid:
        return pipe.fit(X_train, y_train), {}
    cv = StratifiedKFold(n_splits=4, shuffle=True, random_state=RANDOM_STATE)
    search = GridSearchCV(pipe, grid, scoring="average_precision", cv=cv).fit(X_train, y_train)
    params = {k.replace("model__", ""): v for k, v in search.best_params_.items()}
    return search.best_estimator_, params


def choose_cutoff(y_val, val_probs) -> tuple[float, pd.DataFrame]:
    """Pick the validation cutoff with the best F2 (ties go to the higher, less noisy cutoff)."""
    rows = []
    for cutoff in CUTOFF_GRID:
        pred = (val_probs >= cutoff).astype(int)
        rows.append({
            "cutoff": float(cutoff),
            "precision": precision_score(y_val, pred, zero_division=0),
            "recall": recall_score(y_val, pred, zero_division=0),
            "f1": f1_score(y_val, pred, zero_division=0),
            "f2": fbeta_score(y_val, pred, beta=CUTOFF_BETA, zero_division=0),
        })
    table = pd.DataFrame(rows)
    best = table["f2"].max()
    return float(table.loc[table["f2"] == best, "cutoff"].max()), table


def classification_summary(y_true, probs, cutoff: float) -> dict:
    """Confusion matrix + precision/recall/F1 at one cutoff."""
    pred = (np.asarray(probs) >= cutoff).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "cutoff": cutoff,
        "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp),
        "precision": round(float(precision_score(y_true, pred, zero_division=0)), 3),
        "recall": round(float(recall_score(y_true, pred, zero_division=0)), 3),
        "f1": round(float(f1_score(y_true, pred, zero_division=0)), 3),
        "pr_auc": round(float(average_precision_score(y_true, probs)), 3),
    }


def subgroup_recall(X, y, probs, cutoff: float) -> pd.DataFrame:
    """Recall and warning rate per condition (small groups: read as a warning sign, not proof)."""
    frame = X.copy()
    frame["is_late"], frame["warn"] = y.to_numpy(), (np.asarray(probs) >= cutoff).astype(int)
    out = []
    for col in ["is_rainy", "is_peak_hour", "distance_band"]:
        for value, grp in frame.groupby(col):
            late = grp[grp["is_late"] == 1]
            out.append({
                "group": f"{col}={value}",
                "orders": len(grp),
                "late_orders": len(late),
                "caught": int(late["warn"].sum()),
                "recall": round(late["warn"].mean(), 2) if len(late) else None,
                "warning_rate": round(grp["warn"].mean(), 2),
            })
    return pd.DataFrame(out)


def train_and_save() -> pd.DataFrame:
    """Compare baseline + candidate pipelines on validation and save the best model."""
    orders = add_domain_features(pd.read_csv(DATA_PATH))
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(orders)

    rows, fitted = [], {}
    for name, clf, grid in candidate_searches():
        pipe, params = fit_candidate(clf, grid, X_train, y_train)
        probs = pipe.predict_proba(X_val)[:, 1]
        preds = pipe.predict(X_val)  # default 0.5 rule: same for every model
        label = f"{name}({', '.join(f'{k}={v}' for k, v in params.items())})" if params else name
        rows.append({
            "Model": label,
            "Val Precision": round(precision_score(y_val, preds, zero_division=0), 2),
            "Val Recall": round(recall_score(y_val, preds, zero_division=0), 2),
            "Val F1": round(f1_score(y_val, preds, zero_division=0), 2),
            "Val PR-AUC": round(average_precision_score(y_val, probs), 2),
        })
        fitted[label] = (pipe, probs, params, name)

    scoreboard = pd.DataFrame(rows)
    # Winner = best validation PR-AUC among real models (threshold-free, so the cutoff is chosen next).
    real = scoreboard[~scoreboard["Model"].str.startswith("DummyClassifier")]
    best_label = real.sort_values("Val PR-AUC", ascending=False, kind="stable").iloc[0]["Model"]
    best_pipe, val_probs, best_params, best_family = fitted[best_label]

    cutoff, cutoff_table = choose_cutoff(y_val, val_probs)
    val_summary = classification_summary(y_val, val_probs, cutoff)

    # Sealed test set: touched exactly once, after model and cutoff are locked.
    test_probs = best_pipe.predict_proba(X_test)[:, 1]
    test_summary = classification_summary(y_test, test_probs, cutoff)

    # Error analysis on validation: show the single most confident FP and the most missed FN.
    val_view = orders.loc[X_val.index].assign(prob_late=val_probs.round(3))
    val_pred = (val_probs >= cutoff).astype(int)
    fps = val_view[(val_pred == 1) & (y_val == 0)].sort_values("prob_late", ascending=False)
    fns = val_view[(val_pred == 0) & (y_val == 1)].sort_values("prob_late", ascending=True)
    errors = pd.concat([fps.head(2).assign(error="FP"), fns.head(2).assign(error="FN")])

    held_out = pd.concat([X_val, X_test])
    subgroups = subgroup_recall(
        held_out, pd.concat([y_val, y_test]), np.concatenate([val_probs, test_probs]), cutoff
    )

    ARTIFACT_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipe, ARTIFACT_PATH)
    errors.to_csv(ERRORS_PATH, index=False)
    METADATA_PATH.write_text(json.dumps({
        "model": best_label,
        "family": best_family,
        "params": {k: (None if v is None else v) for k, v in best_params.items()},
        "cutoff": cutoff,
        "cutoff_rule": f"max F{CUTOFF_BETA:g} on validation",
        "split": "60/20/20 stratified, random_state=42",
        "rows": {"train": len(X_train), "validation": len(X_val), "test": len(X_test)},
        "late_rows": {"train": int(y_train.sum()), "validation": int(y_val.sum()), "test": int(y_test.sum())},
        "validation": val_summary,
        "test": test_summary,
        "raw_features": RAW_FEATURES,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "rejected_columns": REJECTED_COLUMNS,
        "training_ranges": {
            c: [float(X_train[c].min()), float(X_train[c].max())] for c in RAW_FEATURES
        },
        "sklearn_version": sklearn.__version__,
    }, indent=2))

    pd.set_option("display.width", 200)
    print("=== DeliveryIQ Validation Scoreboard (same 60 validation rows for every model) ===")
    print(scoreboard.to_string(index=False))
    print(f"\nWinner: {best_label}  (best validation PR-AUC)")
    print(f"\n=== Cutoff search on validation (rule: max F{CUTOFF_BETA:g}) ===")
    print(cutoff_table.round(2).to_string(index=False))
    print(f"\nChosen cutoff: {cutoff}")
    print(f"Validation @ cutoff: {val_summary}")
    print(f"SEALED TEST @ cutoff: {test_summary}")
    print("\n=== Example mistakes on validation (saved to artifacts/error_analysis.csv) ===")
    print(errors.drop(columns=["order_id"]).to_string())
    print("\n=== Subgroup check on held-out rows (validation + test) ===")
    print(subgroups.to_string(index=False))
    print(f"\nSaved winner -> {ARTIFACT_PATH}")
    return scoreboard


if __name__ == "__main__":
    train_and_save()
