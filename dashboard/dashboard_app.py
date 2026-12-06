"""
CarbonLens interactive dashboard.

Run from the project root:
    streamlit run dashboard/dashboard_app.py

All data shown here is SYNTHETIC and the emission factors are illustrative
placeholders. The dashboard is a demonstration, not a carbon accounting tool.
"""

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.api.predictor import load_artifact, predict_line

REPORTS = Path("reports")
MODELS = Path("models")
COUNTRIES = ["IN", "CN", "DE", "US", "VN", "AE"]
PLANTS = ["1000", "1100", "1200"]

st.set_page_config(
    page_title="CarbonLens | Scope 3 & Green AI Telemetry",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=IBM+Plex+Sans:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'IBM Plex Sans', -apple-system, BlinkMacSystemFont, sans-serif;
    }
    .block-container {
        max-width: 1120px;
        padding-top: 2.2rem;
        padding-bottom: 3rem;
    }
    .cl-header {
        border-bottom: 1px solid #D5DDD8;
        padding-bottom: 1.25rem;
        margin-bottom: 1.5rem;
    }
    .cl-eyebrow {
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.74rem;
        font-weight: 600;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: #0F766E;
        margin-bottom: 0.35rem;
    }
    .cl-title {
        font-size: 2.05rem;
        font-weight: 700;
        color: #102A22;
        letter-spacing: -0.025em;
        line-height: 1.15;
        margin: 0 0 0.45rem 0;
    }
    .cl-subtitle {
        font-size: 0.96rem;
        color: #42544D;
        margin: 0;
        line-height: 1.5;
    }
    .cl-banner {
        display: inline-block;
        margin-top: 0.75rem;
        padding: 0.3rem 0.65rem;
        background-color: #E6F2EF;
        border: 1px solid #B8D8D0;
        border-radius: 4px;
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.75rem;
        color: #0D5C56;
    }
    .cl-card {
        background: #FFFFFF;
        border: 1px solid #D8E0DC;
        border-radius: 6px;
        padding: 1.1rem 1.25rem;
        margin-bottom: 0.75rem;
    }
    .cl-card-label {
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.72rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #52665E;
        margin-bottom: 0.35rem;
    }
    .cl-card-value {
        font-family: 'IBM Plex Mono', monospace;
        font-size: 1.65rem;
        font-weight: 600;
        color: #102A22;
        line-height: 1.2;
    }
    .cl-card-unit {
        font-size: 0.85rem;
        font-weight: 400;
        color: #52665E;
    }
    .cl-section-title {
        font-size: 1.1rem;
        font-weight: 600;
        color: #102A22;
        letter-spacing: -0.01em;
        margin: 0.5rem 0 0.75rem 0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def get_artifact():
    return load_artifact()


st.markdown(
    """
    <div class="cl-header">
        <div class="cl-eyebrow">SAP MM Procurement &bull; Green AI Telemetry</div>
        <h1 class="cl-title">CarbonLens</h1>
        <p class="cl-subtitle">
            Scope 3 Category 1 purchase-order emissions estimation paired with model-level energy and CO2e accounting.
        </p>
        <div class="cl-banner">SIMULATION MODE &mdash; Synthetic SAP-style records &amp; illustrative placeholder emission factors</div>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_estimate, tab_green, tab_about = st.tabs(
    ["01 / Line-Item Estimator", "02 / Green AI Benchmark", "03 / Methodology & Limits"]
)

with tab_estimate:
    try:
        artifact = get_artifact()
    except FileNotFoundError:
        st.error("Model artifact not found. Run `python -m src.models.train_final` first.")
        st.stop()

    factors = artifact["factors"]
    st.markdown('<div class="cl-section-title">Purchase Order Line Parameters (EKPO / MARA / LFA1)</div>', unsafe_allow_html=True)

    c_mat, c_qty, c_price = st.columns([1.4, 1, 1])
    with c_mat:
        material = st.selectbox("Material Group (MATKL)", sorted(factors))
        unit = factors[material]["unit"]
    with c_qty:
        quantity = st.number_input(
            f"Order Quantity ({unit})", min_value=0.1, value=500.0, step=10.0
        )
    with c_price:
        price = st.number_input(
            "Net Unit Price (INR)", min_value=0.1, value=75.0, step=5.0
        )

    c_country, c_plant, c_month = st.columns([1, 1, 1.4])
    with c_country:
        country = st.selectbox("Vendor Country (LAND1)", COUNTRIES)
    with c_plant:
        plant = st.selectbox("Receiving Plant (WERKS)", PLANTS)
    with c_month:
        month = st.slider("PO Posting Month", 1, 12, 6)

    st.write("")
    if st.button("Compute Line Emissions", type="primary"):
        line = {
            "MATKL": material,
            "MEINS": unit,
            "MENGE": quantity,
            "NETPR": price,
            "LAND1": country,
            "WERKS": plant,
            "month": month,
        }
        try:
            out = predict_line(line, artifact)
        except ValueError as e:
            st.error(str(e))
        else:
            st.markdown("---")
            st.markdown('<div class="cl-section-title">Inference Output</div>', unsafe_allow_html=True)
            m1, m2, m3 = st.columns(3)
            with m1:
                st.markdown(
                    f"""
                    <div class="cl-card">
                        <div class="cl-card-label">ML Model Estimate</div>
                        <div class="cl-card-value">{out['co2e_kg']:,.1f} <span class="cl-card-unit">kg CO2e</span></div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with m2:
                st.markdown(
                    f"""
                    <div class="cl-card">
                        <div class="cl-card-label">Quantity &times; Factor Baseline</div>
                        <div class="cl-card-value">{out['quantity_based_estimate_kg']:,.1f} <span class="cl-card-unit">kg CO2e</span></div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with m3:
                st.markdown(
                    f"""
                    <div class="cl-card">
                        <div class="cl-card-label">Total Line Spend</div>
                        <div class="cl-card-value">{quantity * price:,.0f} <span class="cl-card-unit">INR</span></div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            st.caption(f"Served by **{out['model']}** — {out['note']}")

with tab_green:
    st.markdown('<div class="cl-section-title">Predictive Error vs. Training Carbon Footprint</div>', unsafe_allow_html=True)
    metrics_path = REPORTS / "green_metrics.csv"
    if not metrics_path.exists():
        st.warning(
            "reports/green_metrics.csv not found. Run `python -m src.models.train_green`."
        )
    else:
        df = pd.read_csv(metrics_path)
        st.dataframe(df, use_container_width=True, hide_index=True)

        left, right = st.columns(2)
        png = REPORTS / "accuracy_vs_carbon.png"
        if png.exists():
            with left:
                st.image(str(png), caption="Accuracy vs. training carbon cost (synthetic test split)")
        with right:
            st.caption("Training carbon cost per fit (mg CO2e) — lower is cleaner")
            st.bar_chart(df.set_index("model")["train_co2_mg"], color="#0F766E")

        card_path = MODELS / "model_card.json"
        if card_path.exists():
            card = json.loads(card_path.read_text())
            selected = card.get("build_model") or card.get("model_name", "unknown")
            st.markdown(
                f"""
                <div class="cl-card">
                    <div class="cl-card-label">Active Production Artifact</div>
                    <div style="color:#102A22; font-size:0.95rem;">
                        <strong>{selected}</strong> selected via rule: <code>{card['selection_rule']}</code>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

with tab_about:
    st.markdown('<div class="cl-section-title">System Architecture</div>', unsafe_allow_html=True)
    st.write(
        "CarbonLens estimates line-item greenhouse gas emissions across SAP-style procurement tables "
        "(EKKO, EKPO, MARA, LFA1) while simultaneously metering the compute energy and CO2e footprint "
        "of candidate ML models using CodeCarbon and MLflow."
    )
    st.markdown('<div class="cl-section-title">Known Limitations &amp; Scope</div>', unsafe_allow_html=True)
    st.markdown(
        "- **Synthetic records:** Generated by a local script to validate the end-to-end engineering pipeline; does not reflect real enterprise procurement variance.\n"
        "- **Unverified SAP subset:** Table and column identifiers (`EKKO`, `EKPO`, `MARA`, `LFA1`) represent a simplified subset not yet cross-checked against SAP API Business Hub schemas.\n"
        "- **Placeholder emission factors:** Intensity factors are illustrative placeholders rather than licensed DEFRA or EPA datasets.\n"
        "- **Model inductive bias:** `linear_ridge` achieves top accuracy partly because the synthetic generator follows a structured multiplicative relationship.\n"
        "- **Hardware-dependent telemetry:** CodeCarbon readings are regional grid estimates (`IND`) and include start/stop measurement overhead."
    )