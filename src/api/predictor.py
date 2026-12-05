"""Prediction logic for the CarbonLens API (no web code in here, so it is easy to test)."""

import os
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.models.train_baseline import CAT_FEATURES, NUM_FEATURES

DEFAULT_MODEL_PATH = "models/carbonlens_model.joblib"


@lru_cache(maxsize=1)
def load_artifact(path: str = None):
    model_path = Path(
        path or os.environ.get("CARBONLENS_MODEL_PATH", DEFAULT_MODEL_PATH)
    )
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")
    return joblib.load(model_path)


def build_features(line: dict, factors: dict):
    """Turn one PO line into the exact feature columns used in training.
    Returns (feature_row_dataframe, quantity_based_estimate_kg)."""
    matkl = line["MATKL"]
    if matkl not in factors:
        raise ValueError(f"Unknown material group '{matkl}'. Known: {sorted(factors)}")
    if line["MEINS"] != factors[matkl]["unit"]:
        raise ValueError(
            f"Unit for {matkl} must be '{factors[matkl]['unit']}', got '{line['MEINS']}'"
        )
    if line["MENGE"] <= 0 or line["NETPR"] <= 0:
        raise ValueError("MENGE and NETPR must be positive")
    if not 1 <= line["month"] <= 12:
        raise ValueError("month must be between 1 and 12")

    menge, netpr = float(line["MENGE"]), float(line["NETPR"])
    netwr = menge * netpr
    qty_estimate = menge * factors[matkl]["ef"]
    row = {
        "log_menge": np.log1p(menge),
        "log_netwr": np.log1p(netwr),
        "log_netpr": np.log1p(netpr),
        "log_qty_estimate": np.log1p(qty_estimate),
        "month": line["month"],
        "MATKL": matkl,
        "MEINS": line["MEINS"],
        "LAND1": line["LAND1"],
        "WERKS": line["WERKS"],
    }
    return pd.DataFrame([row])[NUM_FEATURES + CAT_FEATURES], qty_estimate


def predict_line(line: dict, artifact: dict = None) -> dict:
    artifact = artifact or load_artifact()
    X, qty_estimate = build_features(line, artifact["factors"])
    log_pred = float(artifact["pipeline"].predict(X)[0])
    co2e = max(float(np.expm1(log_pred)), 0.0)
    return {
        "co2e_kg": round(co2e, 3),
        "quantity_based_estimate_kg": round(qty_estimate, 3),
        "model": artifact["model_name"],
        "note": "Estimate from a model trained on synthetic data; illustrative only.",
    }
