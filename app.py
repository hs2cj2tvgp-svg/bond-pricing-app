import streamlit as st
import pandas as pd
from pricing_engine import run_pricing

# =====================
# PAGE CONFIG
# =====================
st.set_page_config(
    page_title="Bond Pricing Engine",
    layout="wide"
)

st.title("📊 Bond Pricing & Liquidity Engine")

st.markdown(
    "This application prices bonds using an NSS yield curve, "
    "calibrated on liquid instruments and adjusted for liquidity effects."
)

# =====================
# SIDEBAR - INPUTS
# =====================
st.sidebar.header("Inputs")

uploaded_file = st.sidebar.file_uploader(
    "Upload Bond Cashflow Excel",
    type=["xlsx"]
)

st.sidebar.markdown("---")

# --- Bond Type Selection
bond_sector = st.sidebar.radio(
    "Bond Sector",
    ["All", "Government", "Corporate"],
    horizontal=True
)

st.sidebar.markdown("---")

# --- Liquidity Inputs
liquidity_days = st.sidebar.slider(
    "Liquidity Threshold (days)",
    min_value=0,
    max_value=180,
    value=30,
    step=5
)

liquidity_spread = st.sidebar.number_input(
    "Liquidity Spread (decimal)",
    min_value=0.0,
    max_value=0.10,
    value=0.01,
    step=0.001,
    format="%.3f"
)

st.sidebar.markdown("---")

run_button = st.sidebar.button("🚀 Run Pricing")

# =====================
# MAIN LOGIC
# =====================
if run_button:
    if uploaded_file is None:
        st.error("❌ Please upload an Excel file.")
    else:
        try:
            cashflow_df = pd.read_excel(uploaded_file)

            sector_x_params = {
                "GOV": 0.0,
                "BANK": 0.05,
                "CORP": 0.10,
            }

            # --- Run pricing engine
            result = run_pricing(
                cashflow_df=cashflow_df,
                liquidity_days=liquidity_days,
                liquidity_spread=liquidity_spread,
                sector_x_params=sector_x_params,
            )

            st.success("✅ Pricing completed successfully")

            # =====================
            # RESULTS TABLE
            # =====================
            st.subheader("📋 Bond Pricing Results")

            st.dataframe(
                result["bond_table"],
                width="stretch"
            )

            # =====================
            # YIELD CURVE
            # =====================
            st.subheader("📈 Fitted Yield Curve")

            curve_df = pd.DataFrame({
                "Maturity (Years)": result["yield_curve_x"],
                "Yield": result["yield_curve_y"],
            })

            st.line_chart(
                curve_df,
                x="Maturity (Years)",
                y="Yield",
                width="stretch"
            )

            # =====================
            # MODEL QUALITY
            # =====================
            st.subheader("📐 Model Fit Quality")

            col1, col2 = st.columns(2)

            with col1:
                st.metric(
                    label="RMSE",
                    value=f"{result['rmse']:.6f}"
                )

            with col2:
                st.metric(
                    label="Number of Bonds",
                    value=len(result["bond_table"])
                )

            # =====================
            # PARAMETERS
            # =====================
            st.subheader("⚙️ Optimized NSS Parameters")

            param_names = ["β0", "β1", "β2", "β3", "τ1", "τ2"]
            optimized_params = result["params"]

            param_df = pd.DataFrame({
                "Parameter": param_names,
                "Value": optimized_params
            })

            param_df["Value"] = param_df["Value"].map(lambda x: f"{x:.6f}")

            st.table(param_df)

        except Exception as e:
            st.error("❌ An error occurred during pricing")
            st.exception(e)
