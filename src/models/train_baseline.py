"""
CarbonLens - first modelling script.

Goal: predict emissions (kg CO2e) for each purchase-order line, using only
information that is known when the PO is created. The hidden ground truth
(ground_truth.csv) is used ONLY as the target, never as an input feature.

We compare four approaches on a time-based split (train on earlier POs,
test on later POs, which mimics real use):

  1. spend_based     : emissions = spend x (median kg CO2e per INR of that material group)
  2. quantity_based  : emissions = quantity x published factor of that material group
  3. linear          : linear regression on engineered features
  4. gradient_boost  : gradient boosting on the same features

Run from the project root (after generate_data.py):
    python src/models/train_baseline.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RAW = Path("data/raw")
REPORTS = Path("reports")
SPLIT_DATE = "2026-01-01"  # train: before this date, test: from this date on


def load_dataset():
    ekko = pd.read_csv(RAW / "EKKO.csv", dtype={"EBELN": str, "LIFNR": str})
    ekpo = pd.read_csv(
        RAW / "EKPO.csv", dtype={"EBELN": str, "EBELP": str, "MATNR": str}
    )
    lfa1 = pd.read_csv(RAW / "LFA1.csv", dtype={"LIFNR": str})
    truth = pd.read_csv(RAW / "ground_truth.csv", dtype={"EBELN": str, "EBELP": str})
    factors = pd.read_csv(RAW / "emission_factors.csv")

    df = (
        ekpo.merge(ekko, on="EBELN", how="left")
        .merge(lfa1[["LIFNR", "LAND1"]], on="LIFNR", how="left")
        .merge(factors[["MATKL", "EF_KG_CO2E_PER_UNIT"]], on="MATKL", how="left")
        .merge(truth, on=["EBELN", "EBELP"], how="left")
    )
    df["BEDAT"] = pd.to_datetime(df["BEDAT"])
    return df


def add_features(df):
    df = df.copy()
    df["month"] = df["BEDAT"].dt.month
    df["log_menge"] = np.log1p(df["MENGE"])
    df["log_netwr"] = np.log1p(df["NETWR"])
    df["log_netpr"] = np.log1p(df["NETPR"])
    # published-factor estimate: reference data, known at PO time (not the hidden truth)
    df["qty_estimate_kg"] = df["MENGE"] * df["EF_KG_CO2E_PER_UNIT"]
    df["log_qty_estimate"] = np.log1p(df["qty_estimate_kg"])
    return df


NUM_FEATURES = ["log_menge", "log_netwr", "log_netpr", "log_qty_estimate", "month"]
CAT_FEATURES = ["MATKL", "MEINS", "LAND1", "WERKS"]


def make_preprocessor():
    return ColumnTransformer(
        [
            ("num", StandardScaler(), NUM_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_FEATURES),
        ]
    )


def score(name, y_true, y_pred):
    y_pred = np.clip(y_pred, 0, None)
    mae = mean_absolute_error(y_true, y_pred)
    # percentage error on the total (robust to tiny individual values)
    total_err_pct = 100 * (y_pred.sum() - y_true.sum()) / y_true.sum()
    # typical (median) absolute percentage error per line
    mdape = 100 * np.median(np.abs(y_pred - y_true) / np.clip(y_true, 1e-9, None))
    r2_log = r2_score(np.log1p(y_true), np.log1p(y_pred))
    return {
        "model": name,
        "MAE_kg": round(mae, 1),
        "median_APE_%": round(mdape, 1),
        "total_error_%": round(total_err_pct, 2),
        "R2_on_log": round(r2_log, 4),
    }


def main():
    df = add_features(load_dataset())
    train = df[df["BEDAT"] < SPLIT_DATE].copy()
    test = df[df["BEDAT"] >= SPLIT_DATE].copy()
    print(f"train lines: {len(train)}   test lines: {len(test)}")

    y_train = train["CO2E_TRUE_KG"].to_numpy()
    y_test = test["CO2E_TRUE_KG"].to_numpy()
    results = []

    # 1. spend-based: median kg CO2e per INR for each material group (learned on train)
    train["kg_per_inr"] = train["CO2E_TRUE_KG"] / train["NETWR"]
    per_inr = train.groupby("MATKL")["kg_per_inr"].median()
    pred = test["NETWR"] * test["MATKL"].map(per_inr)
    results.append(score("spend_based", y_test, pred.to_numpy()))

    # 2. quantity-based: quantity x published factor
    results.append(score("quantity_based", y_test, test["qty_estimate_kg"].to_numpy()))

    # 3 and 4: learned models, trained on log(emissions) to handle the wide range
    models = {
        "linear": Ridge(alpha=1.0),
        "gradient_boost": HistGradientBoostingRegressor(
            max_iter=300, learning_rate=0.08, random_state=42
        ),
    }
    for name, reg in models.items():
        pipe = Pipeline([("prep", make_preprocessor()), ("reg", reg)])
        pipe.fit(train[NUM_FEATURES + CAT_FEATURES], np.log1p(y_train))
        pred = np.expm1(pipe.predict(test[NUM_FEATURES + CAT_FEATURES]))
        results.append(score(name, y_test, pred))

    out = pd.DataFrame(results)
    print("\nResults on the test set (later POs):")
    print(out.to_string(index=False))

    REPORTS.mkdir(exist_ok=True)
    out.to_csv(REPORTS / "baseline_metrics.csv", index=False)
    print("\nsaved reports/baseline_metrics.csv")


if __name__ == "__main__":
    main()
