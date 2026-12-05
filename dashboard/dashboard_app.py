"""
CarbonLens dashboard (Streamlit).

Run from the project root:
    streamlit run dashboard/app.py

All data shown here is SYNTHETIC and the emission factors are illustrative
placeholders. The dashboard is a demonstration, not a carbon-accounting tool.
"""

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

# make "import src..." work when Streamlit runs this file from the dashboard/ folder
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.api.predictor import load_artifact, predict_line

REPORTS = Path("reports")
MODELS = Path("models")
COUNTRIES = ["IN", "CN", "DE", "US", "VN", "AE"]
PLANTS = ["1000", "1100", "1200"]

st.set_page_config(page_title="CarbonLens", page_icon="🌍", layout="wide")


@st.cache_resource
def get_artifact():
    return load_artifact()


st.title("🌍 CarbonLens")
st.caption(
    "Carbon-aware ML on SAP-style procurement data, with Green AI energy tracking. "
    "**All data is synthetic and emission factors are illustrative placeholders.**"
)

tab_estimate, tab_green, tab_about = st.tabs(
    ["Estimate a purchase", "Green AI results", "About & limits"]
)

# ---------------------------------------------------------------- tab 1
with tab_estimate:
    try:
        artifact = get_artifact()
    except FileNotFoundError:
        st.error("Model file not found. Run `python -m src.models.train_final` first.")
        st.stop()

    factors = artifact["factors"]
    st.subheader("Score one purchase-order line")

    material = st.selectbox("Material group (MATKL)", sorted(factors))
    unit = factors[material]["unit"]
    col1, col2, col3 = st.columns(3)
    with col1:
        quantity = st.number_input(
            f"Quantity ({unit})", min_value=0.1, value=500.0, step=10.0
        )
        price = st.number_input(
            "Net price per unit (INR)", min_value=0.1, value=75.0, step=5.0
        )
    with col2:
        country = st.selectbox("Vendor country (LAND1)", COUNTRIES)
        plant = st.selectbox("Plant (WERKS)", PLANTS)
    with col3:
        month = st.slider("Month of purchase order", 1, 12, 6)

    if st.button("Estimate emissions", type="primary"):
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
            m1, m2, m3 = st.columns(3)
            m1.metric("Model estimate (kg CO2e)", f"{out['co2e_kg']:,.1f}")
            m2.metric(
                "Quantity x factor (kg CO2e)",
                f"{out['quantity_based_estimate_kg']:,.1f}",
            )
            m3.metric("Spend (INR)", f"{quantity * price:,.0f}")
            st.caption(f"Model used: **{out['model']}**. {out['note']}")

# ---------------------------------------------------------------- tab 2
with tab_green:
    st.subheader("Accuracy vs the carbon cost of the AI itself")
    metrics_path = REPORTS / "green_metrics.csv"
    if not metrics_path.exists():
        st.warning(
            "reports/green_metrics.csv not found. Run `python -m src.models.train_green`."
        )
    else:
        df = pd.read_csv(metrics_path)
        st.dataframe(df, use_container_width=True, hide_index=True)

        lo, hi = df["train_co2_mg"].min(), df["train_co2_mg"].max()
        err_lo, err_hi = df["median_APE_%"].min(), df["median_APE_%"].max()
        st.info(
            f"Typical error differs by only about {err_hi - err_lo:.1f} percentage points "
            f"across models, but training carbon differs by about {hi / lo:.0f}x "
            f"({lo:.2f} mg vs {hi:.2f} mg CO2e per fit). "
            "These are CodeCarbon estimates on one machine and include some fixed overhead."
        )

        left, right = st.columns(2)
        with left:
            png = REPORTS / "accuracy_vs_carbon.png"
            if png.exists():
                st.image(str(png), caption="Accuracy vs carbon cost (synthetic data)")
        with right:
            st.caption("Training carbon cost per fit (mg CO2e), lower is greener")
            st.bar_chart(df.set_index("model")["train_co2_mg"])

    card_path = MODELS / "model_card.json"
    if card_path.exists():
        card = json.loads(card_path.read_text())
        st.subheader("Model served by the API")
        st.write(
            f"**{card['model_name']}** was chosen with the rule: {card['selection_rule']}."
        )

# ---------------------------------------------------------------- tab 3
with tab_about:
    st.subheader("What this project is")
    st.write(
        "CarbonLens estimates the emissions of purchase-order lines from SAP-style tables "
        "(EKKO, EKPO, MARA, LFA1) and measures the energy and CO2 cost of the models that "
        "do the estimating, so accuracy and carbon cost can be compared."
    )
    st.subheader("Limits you should know about")
    st.markdown(
        "- The data is **synthetic**, generated by a script I wrote. Results show that the "
        "pipeline works, not how it would perform on real company data.\n"
        "- Table and column names are a **simplified subset** of SAP and were not verified "
        "against SAP documentation.\n"
        "- Emission factors are **illustrative placeholders**, not published values.\n"
        "- The simple linear model wins partly because the synthetic emissions follow a "
        "simple multiplicative pattern.\n"
        "- CodeCarbon values are **estimates** and vary by machine."
    )
