"""Tests for DeliveryIQ: leakage guards, reproducible training, fresh reload, input validation."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

STARTER_DIR = Path(__file__).resolve().parent.parent
if str(STARTER_DIR) not in sys.path:
    sys.path.insert(0, str(STARTER_DIR))

import pipeline
import predict
import train

VALID_ORDER = {
    "distance_km": 6.8, "item_count": 3, "estimated_prep_mins": 11, "is_rainy": 1, "is_peak_hour": 1,
}


@pytest.fixture(scope="module", autouse=True)
def isolated_artifacts(tmp_path_factory):
    """Train into a temp folder so tests never overwrite your real artifacts/ folder."""
    art = tmp_path_factory.mktemp("artifacts")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(train, "ARTIFACT_PATH", art / "deliveryiq_v1.joblib")
        mp.setattr(train, "METADATA_PATH", art / "metadata.json")
        mp.setattr(train, "ERRORS_PATH", art / "error_analysis.csv")
        mp.setattr(predict, "ARTIFACT_PATH", art / "deliveryiq_v1.joblib")
        mp.setattr(predict, "METADATA_PATH", art / "metadata.json")
        train.train_and_save()
        yield


def test_train_and_fresh_predict():
    """train.py saves the model and predict.py scores a valid row from the reloaded file."""
    assert train.ARTIFACT_PATH.exists()
    res = predict.score_order(VALID_ORDER, threshold=0.35)
    assert 0.0 <= res["prob_late"] <= 1.0


def test_scoreboard_has_baseline_and_three_models():
    board = train.train_and_save()
    assert len(board) == 4
    assert board["Model"].iloc[0].startswith("DummyClassifier")
    dummy = board.iloc[0]
    assert dummy["Val Recall"] == 0.0  # the baseline never warns, so any real model must beat it
    assert board["Val PR-AUC"].iloc[1:].max() > dummy["Val PR-AUC"]


def test_leaky_columns_never_used_as_features():
    for leaked in pipeline.REJECTED_COLUMNS:
        assert leaked not in pipeline.SAFE_FEATURES
    orders = pd.read_csv(train.DATA_PATH)
    # Proof the rejection is justified: is_late is exactly delivery_mins > 30.
    assert ((orders["delivery_mins"] > 30).astype(int) == orders["is_late"]).all()


def test_split_is_reproducible_and_disjoint():
    orders = pipeline.add_domain_features(pd.read_csv(train.DATA_PATH))
    a = train.split_data(orders)
    b = train.split_data(orders)
    X_train, X_val, X_test = a[0], a[1], a[2]
    assert (len(X_train), len(X_val), len(X_test)) == (180, 60, 60)
    assert list(X_val.index) == list(b[1].index)
    assert not (set(X_train.index) & set(X_val.index) | set(X_train.index) & set(X_test.index)
                | set(X_val.index) & set(X_test.index))


def test_scaler_is_fitted_on_training_rows_only():
    orders = pipeline.add_domain_features(pd.read_csv(train.DATA_PATH))
    X_train, X_val, _, y_train, _, _ = train.split_data(orders)
    pipe = pipeline.build_pipeline().fit(X_train, y_train)
    scaler = pipe.named_steps["prep"].named_transformers_["num"].named_steps["scale"]
    idx = pipeline.NUMERIC_FEATURES.index("distance_km")
    assert scaler.mean_[idx] == pytest.approx(X_train["distance_km"].mean())
    assert scaler.mean_[idx] != pytest.approx(orders["distance_km"].mean())


def test_domain_features_use_checkout_columns_only():
    df = pd.DataFrame([{"distance_km": 5.0, "estimated_prep_mins": 10}])
    out = pipeline.add_domain_features(df)
    assert out.loc[0, "estimated_total_mins"] == 20.0  # 10 + 2 * 5
    assert out.loc[0, "distance_band"] == "medium"


def test_saved_model_matches_fresh_load():
    import joblib
    model = joblib.load(train.ARTIFACT_PATH)
    again = joblib.load(train.ARTIFACT_PATH)
    row = pipeline.add_domain_features(pd.DataFrame([VALID_ORDER]))[pipeline.SAFE_FEATURES]
    assert np.allclose(model.predict_proba(row), again.predict_proba(row))


def test_invalid_order_rejected():
    """Pydantic rejects negative distance before reaching the model."""
    with pytest.raises(ValidationError):
        predict.score_order({**VALID_ORDER, "distance_km": -5.0})


@pytest.mark.parametrize(
    "bad",
    [
        {"distance_km": 0}, {"distance_km": 51}, {"distance_km": float("nan")},
        {"item_count": 0}, {"item_count": 2.5}, {"estimated_prep_mins": 0},
        {"estimated_prep_mins": 500}, {"is_rainy": 2}, {"is_peak_hour": -1}, {"distance_km": "far"},
    ],
)
def test_out_of_range_inputs_rejected_before_model(bad):
    class Boom:
        def predict_proba(self, *_):
            raise AssertionError("model must not be called for invalid input")

    with pytest.raises(ValidationError):
        predict.score_order({**VALID_ORDER, **bad}, model=Boom())


def test_missing_field_rejected():
    order = {k: v for k, v in VALID_ORDER.items() if k != "is_rainy"}
    with pytest.raises(ValidationError):
        predict.score_order(order)


def test_threshold_changes_decision_not_probability():
    low = predict.score_order(VALID_ORDER, threshold=0.05)
    high = predict.score_order(VALID_ORDER, threshold=0.99)
    assert low["prob_late"] == high["prob_late"]
    assert low["warn_late"] and not high["warn_late"]


def test_out_of_training_range_is_flagged():
    res = predict.score_order({**VALID_ORDER, "distance_km": 30})
    assert "distance_km" in res["note"]


def test_batch_rejects_bad_rows_but_scores_good_ones():
    scored = predict.score_csv(train.ROOT / "data" / "new_orders_with_errors.csv")
    assert len(scored) == 6
    assert scored["status"].eq("OK").sum() == 3
    rejected = scored[scored["status"].str.startswith("REJECTED")]
    assert len(rejected) == 3 and rejected["prob_late"].isna().all()
    assert not rejected["warn_late"].any()


def test_batch_missing_column_raises(tmp_path):
    bad = tmp_path / "bad.csv"
    bad.write_text("distance_km,item_count\n3,2\n")
    with pytest.raises(ValueError, match="missing required column"):
        predict.score_csv(bad)
