"""
CarbonLens - choose the model to serve, train it, and save it.

Carbon-aware selection rule (decided from reports/green_metrics.csv):
  1. find the most accurate model (lowest median error per line);
  2. among all models within TOLERANCE percentage points of that best error,
     pick the one with the LOWEST training carbon cost.

The chosen pipeline is saved with the emission-factor table to
models/carbonlens_model.joblib, which the API loads.

Run from the project root (after train_green):
    python -m src.models.train_final
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from src.models.train_baseline import (
    CAT_FEATURES, NUM_FEATURES, add_features, load_dataset, make_preprocessor,
)
from src.models.train_green import get_models

REPORTS = Path("reports")
MODEL_DIR = Path("models")
TOLERANCE_PP = 1.0  # accept models within 1 percentage point of the best median error


def choose_model_name(metrics: pd.DataFrame, tolerance=TOLERANCE_PP):
    best_err = metrics["median_APE_%"].min()
    ok = metrics[metrics["median_APE_%"] <= best_err + tolerance]
    chosen = ok.sort_values("train_co2_mg").iloc[0]
    return chosen["model"], chosen.to_dict(), best_err


def main():
    metrics = pd.read_csv(REPORTS / "green_metrics.csv")
    name, row, best_err = choose_model_name(metrics)
    print(f"Best median error: {best_err}%  | tolerance: {TOLERANCE_PP} pp")
    print(f"Chosen model: {name}  (training CO2 {row['train_co2_mg']} mg per fit)")

    df = add_features(load_dataset())
    X = df[NUM_FEATURES + CAT_FEATURES]
    y = df["CO2E_TRUE_KG"].to_numpy()

    pipe = Pipeline([("prep", make_preprocessor()), ("reg", get_models()[name])])
    pipe.fit(X, np.log1p(y))

    factors = pd.read_csv("data/raw/emission_factors.csv")
    factor_table = {
        r.MATKL: {"unit": r.UNIT, "ef": float(r.EF_KG_CO2E_PER_UNIT)}
        for r in factors.itertuples()
    }

    artifact = {
        "pipeline": pipe,
        "model_name": name,
        "factors": factor_table,
        "evaluation_metrics": row,  # from the time-split evaluation in train_green
        "selection_rule": f"lowest training CO2 within {TOLERANCE_PP} pp of best median error",
        "trained_on_lines": int(len(df)),
        "data_note": "SYNTHETIC data; factors are illustrative placeholders",
    }
    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(artifact, MODEL_DIR / "carbonlens_model.joblib")
    with open(MODEL_DIR / "model_card.json", "w") as f:
        json.dump({k: v for k, v in artifact.items() if k != "pipeline"}, f, indent=2)
    print("saved models/carbonlens_model.joblib and models/model_card.json")


if __name__ == "__main__":
    main()
