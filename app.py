"""
DeliveryIQ - File 4 of 4: app.py
================================
Run from this folder (after train.py):
  streamlit run app.py
"""

from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
from pydantic import ValidationError

from predict import ARTIFACT_PATH, default_threshold, load_metadata, score_csv, score_order
from pipeline import RAW_FEATURES

st.set_page_config(page_title="DeliveryIQ", layout="wide")
st.title("DeliveryIQ: QuickBite Late-Delivery Warning App")
st.caption("Loads the saved `deliveryiq_v1.joblib` pipeline and validates every order before scoring.")

if not ARTIFACT_PATH.exists():
    st.error("Model artifact not found. Run `python train.py` first.")
    st.stop()


@st.cache_resource
def load_model():
    """Load the saved joblib pipeline once per Streamlit session."""
    return joblib.load(ARTIFACT_PATH)


model = load_model()
metadata = load_metadata()
trained_cutoff = default_threshold()

threshold = st.slider(
    f"Warning probability cutoff (validation-chosen default: {trained_cutoff:.2f})",
    0.05, 0.90, float(trained_cutoff), 0.05,
    help="Lower = more warnings (fewer missed late orders, more false alarms).",
)

single_tab, batch_tab, card_tab = st.tabs(["Single order", "Batch CSV upload", "Model Card"])

with single_tab:
    col1, col2, col3, col4, col5 = st.columns(5)
    with col1:
        distance_km = st.number_input("Distance (km)", min_value=0.5, max_value=30.0, value=6.5, step=0.5)
    with col2:
        item_count = st.number_input("Items", min_value=1, max_value=20, value=3, step=1)
    with col3:
        estimated_prep_mins = st.number_input("Est. prep (min)", min_value=2, max_value=60, value=11, step=1)
    with col4:
        is_rainy = st.selectbox("Rainy?", [0, 1], index=1)
    with col5:
        is_peak_hour = st.selectbox("Peak hour?", [0, 1], index=1)

    try:
        result = score_order(
            {
                "distance_km": distance_km,
                "item_count": item_count,
                "estimated_prep_mins": estimated_prep_mins,
                "is_rainy": is_rainy,
                "is_peak_hour": is_peak_hour,
            },
            threshold=threshold,
            model=model,
        )
    except ValidationError as err:
        st.error(f"Invalid order, not scored: {err.errors()[0]['msg']}")
    else:
        label = "WARN: High Late Risk" if result["warn_late"] else "On Time (No Warning)"
        m1, m2 = st.columns(2)
        m1.metric("Predicted Late Probability", f"{result['prob_late']:.1%}")
        m2.metric(f"Decision (cutoff = {threshold:.0%})", label)
        if result["note"]:
            st.warning(result["note"] + ". Treat this score with extra caution.")

with batch_tab:
    st.write(
        "Upload a CSV with these columns: "
        + ", ".join(f"`{c}`" for c in RAW_FEATURES)
        + ". Extra columns are ignored. Invalid rows are rejected, not scored."
    )
    sample = Path(__file__).resolve().parent / "data" / "new_orders.csv"
    if sample.exists():
        st.download_button("Download sample CSV", sample.read_bytes(), "new_orders.csv", "text/csv")

    uploaded = st.file_uploader("Orders CSV", type="csv")
    if uploaded is not None:
        try:
            scored = score_csv(uploaded, threshold=threshold)
        except ValueError as err:
            st.error(str(err))
        except Exception as err:  # unreadable / empty / non-CSV file
            st.error(f"Could not read this file as a CSV: {err}")
        else:
            ok = scored["status"] == "OK"
            c1, c2, c3 = st.columns(3)
            c1.metric("Rows scored", int(ok.sum()))
            c2.metric("Warnings raised", int(scored.loc[ok, "warn_late"].sum()))
            c3.metric("Rows rejected", int((~ok).sum()))
            st.dataframe(scored, width="stretch", hide_index=True)
            st.download_button(
                "Download results", scored.to_csv(index=False).encode(), "deliveryiq_scored.csv", "text/csv"
            )

with card_tab:
    if metadata:
        st.caption(
            f"Model: {metadata['model']} | cutoff {metadata['cutoff']} ({metadata['cutoff_rule']}) | "
            f"scikit-learn {metadata['sklearn_version']}"
        )
    st.markdown((Path(__file__).resolve().parent / "MODEL_CARD.md").read_text(encoding="utf-8"))
