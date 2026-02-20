import pandas as pd
from datetime import datetime
from dateutil.relativedelta import relativedelta
import numpy as np
from scipy.optimize import minimize

FACE_VALUE = 100


# =====================
# NSS MODEL
# =====================
def nss_spot_rate(t, beta0, beta1, beta2, beta3, tau1, tau2):
    if t <= 0:
        return beta0 + beta1

    term1 = beta0
    term2 = beta1 * ((1 - np.exp(-t / tau1)) / (t / tau1))
    term3 = beta2 * (((1 - np.exp(-t / tau1)) / (t / tau1)) - np.exp(-t / tau1))
    term4 = beta3 * (((1 - np.exp(-t / tau2)) / (t / tau2)) - np.exp(-t / tau2))

    return term1 + term2 + term3 + term4


# =====================
# PRICING FUNCTION
# =====================
def calculate_model_price(bond, params, today, sector_x=0.0):
    beta0, beta1, beta2, beta3, tau1, tau2 = params

    coupon_rate = bond["coupon_rate"] / 100
    freq_months = bond["coupon_frequency"]
    coupon_dates = bond["coupon_payment_dates"]
    coupon_cf = FACE_VALUE * coupon_rate * (freq_months / 12)
    price = 0.0

    for i, d in enumerate(coupon_dates):
        payment_date = datetime.strptime(d, "%Y-%m-%d")
        days_diff = (payment_date - today).days
        t_years = days_diff / 365.0

        if days_diff <= 0:
            continue

        r = nss_spot_rate(t_years, beta0, beta1, beta2, beta3, tau1, tau2)

        if not bond["is_liquid"]:
            r = r * (1 + sector_x)

        cf = coupon_cf
        if i == len(coupon_dates) - 1:
            cf += FACE_VALUE

        # Continuous compounding
        price += cf * np.exp(-r * t_years)

    return price


# =====================
# DURATION FUNCTION
# =====================
def calculate_duration(bond, params, today):
    beta0, beta1, beta2, beta3, tau1, tau2 = params

    coupon_rate = bond["coupon_rate"] / 100
    freq_months = bond["coupon_frequency"]
    coupon_dates = bond["coupon_payment_dates"]

    coupon_cf = FACE_VALUE * coupon_rate * (freq_months / 12)
    price, weighted_sum = 0.0, 0.0

    for i, d in enumerate(coupon_dates):
        payment_date = datetime.strptime(d, "%Y-%m-%d")
        days_diff = (payment_date - today).days
        t_years = days_diff / 365.0

        if days_diff <= 0:
            continue

        r = nss_spot_rate(t_years, beta0, beta1, beta2, beta3, tau1, tau2)

        cf = coupon_cf
        if i == len(coupon_dates) - 1:
            cf += FACE_VALUE

        pv = cf * np.exp(-r * t_years)
        price += pv
        weighted_sum += t_years * pv

    return weighted_sum / price if price > 0 else 1.0


# =====================
# OBJECTIVE FUNCTION FOR OPTIMIZATION
# =====================
def objective_function(params, bonds, today):
    error = 0.0

    for bond in bonds.values():
        if not bond["is_liquid"]:
            continue

        model_price = calculate_model_price(bond, params, today)
        market_price = bond["purchase_price"]
        duration = calculate_duration(bond, params, today)

        error += (1 / duration) * (model_price - market_price) ** 2

    return error
# MAIN ENTRY POINT


def run_pricing(
    cashflow_df: pd.DataFrame,
    liquidity_days: int = 10,
    liquidity_spread: float = 0.015,
    sector_x_params: dict | None = None,
):
    today = datetime.today()
    bonds = {}

    # ---------------------
    # DEFAULTS
    # ---------------------
    if sector_x_params is None:
        sector_x_params = {}

    # CREATE BONDS
    # ---------------------
    for i, (_, row) in enumerate(cashflow_df.iterrows(), start=1):
        bonds[f"bond{i}"] = {
            "bond_name": row.iloc[0],
            "purchase_price": row.iloc[1],
            "purchase_date": row.iloc[2],
            "maturity_date": row.iloc[3],
            "coupon_frequency": row.iloc[4],
            "coupon_rate": row.iloc[5],
            "bond_type": str(row.iloc[6]).strip() if len(row) > 6 else "UNKNOWN",
            "sector": str(row.iloc[7]).strip() if len(row) > 7 else "GENERAL",
        }

    # ---------------------
    # PREPROCESS
    # ---------------------
    for bond in bonds.values():
        maturity_date = bond["maturity_date"]
        freq_months = bond["coupon_frequency"]

        coupon_dates = []
        current_date = maturity_date
        while current_date >= today:
            coupon_dates.append(current_date)
            current_date -= relativedelta(months=freq_months)

        bond["coupon_payment_dates"] = [
            d.strftime("%Y-%m-%d") for d in reversed(coupon_dates)
        ]

        p_date = bond["purchase_date"]
        if isinstance(p_date, pd.Timestamp):
            p_date = p_date.to_pydatetime()

        bond["is_liquid"] = (today - p_date).days <= liquidity_days

    # ---------------------
    # OPTIMIZATION (ALL LIQUID)
    # ---------------------
    initial_guess = [0.10, -0.05, 0.02, 0.01, 1.5, 3.0]
    bounds = [
        (0.0, 0.30),
        (-0.30, 0.30),
        (-0.30, 0.30),
        (-0.30, 0.30),
        (0.1, 10.0),
        (0.1, 10.0),
    ]

    result = minimize(
        objective_function,
        initial_guess,
        args=(bonds, today),
        method="L-BFGS-B",
        bounds=bounds,
    )

    params = result.x

    # FINAL PRICING + RMSE
    rows = []
    liq_sse = illiq_sse = 0.0
    liq_n = illiq_n = 0

    for bond in bonds.values():

        price = calculate_model_price(
            bond,
            params,
            today,
            liquidity_spread if not bond["is_liquid"] else 0.0,
        )

        diff = price - bond["purchase_price"]

        if bond["is_liquid"]:
            liq_sse += diff ** 2
            liq_n += 1
        else:
            illiq_sse += diff ** 2
            illiq_n += 1

        rows.append({
            "Bond": bond["bond_name"],
            "Type": bond["bond_type"],
            "Sector": bond["sector"],
            "Liquidity": "LIQUID" if bond["is_liquid"] else "ILLIQUID",
            "MarketPrice": bond["purchase_price"],
            "ModelPrice": price,
            "Diff": diff,
        })
    liq_rmse = (liq_sse / liq_n) ** 0.5 if liq_n > 0 else 0.0
    illiq_rmse = (illiq_sse / illiq_n) ** 0.5 if illiq_n > 0 else 0.0
    total_rmse = (
                         (liq_sse + illiq_sse) / (liq_n + illiq_n)
                 ) ** 0.5 if (liq_n + illiq_n) > 0 else 0.0

    # ---------------------
    # YIELD CURVE
    # ---------------------
    maturities = np.linspace(0.1, 10, 100)
    curve = np.array([nss_spot_rate(t, *params) for t in maturities])

    return {
        "bond_table": pd.DataFrame(rows),
        "yield_curve_x": maturities,
        "yield_curve_y": curve,
        "params": params,
        "rmse": total_rmse,
        "rmse_liquid": liq_rmse,
        "rmse_illiquid": illiq_rmse,
    }
