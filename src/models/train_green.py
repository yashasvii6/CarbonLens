"""
CarbonLens - Green AI comparison.

For each model we record BOTH:
  - accuracy on the test set (later POs), and
  - the energy / CO2 the model itself costs to train and to run predictions
    (measured with CodeCarbon).

Everything is logged to MLflow, and a chart "accuracy vs carbon cost" is saved.

We also report a "break-even reduction": the share of the emissions the model
analyses that must be AVOIDED (thanks to the insights it gives) for the model
to pay back its own carbon footprint. Smaller is better.

Run from the project root:
    python -m src.models.train_green

Notes / honest limits:
  - CodeCarbon gives ESTIMATES (it models power use and uses a grid carbon
    intensity for the chosen country). Treat numbers as approximate.
  - Each fit is very short, so we repeat it several times inside one
    measurement and divide, to get a reading above the noise.
"""

import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw charts to files, no window needed
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
from codecarbon import OfflineEmissionsTracker
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

from src.models.train_baseline import (
    CAT_FEATURES,
    NUM_FEATURES,
    SPLIT_DATE,
    add_features,
    load_dataset,
    make_preprocessor,
    score,
)

REPORTS = Path("reports")
COUNTRY = "IND"  # grid carbon intensity used by CodeCarbon (India)
FIT_REPEATS = 5  # repeat training this many times inside one measurement
PREDICT_REPEATS = 30  # repeat prediction on the test set this many times


def measure(func, repeats):
    """Run func() `repeats` times under CodeCarbon.
    Returns (kg CO2e per run, kWh per run, seconds per run)."""
    tracker = OfflineEmissionsTracker(
        country_iso_code=COUNTRY,
        log_level="error",
        save_to_file=False,
        measure_power_secs=1,
    )
    start = time.perf_counter()
    tracker.start()
    for _ in range(repeats):
        func()
    co2_kg = tracker.stop() or 0.0
    elapsed = time.perf_counter() - start
    data = getattr(tracker, "final_emissions_data", None)
    energy_kwh = float(getattr(data, "energy_consumed", 0.0) or 0.0)
    return co2_kg / repeats, energy_kwh / repeats, elapsed / repeats


def get_models():
    return {
        "linear_ridge": Ridge(alpha=1.0),
        "gb_small": HistGradientBoostingRegressor(
            max_iter=40, max_depth=3, learning_rate=0.1, random_state=42
        ),
        "gb_full": HistGradientBoostingRegressor(
            max_iter=300, learning_rate=0.08, random_state=42
        ),
        "xgboost": XGBRegressor(
            n_estimators=300, learning_rate=0.08, max_depth=6, random_state=42, n_jobs=4
        ),
    }


def main():
    df = add_features(load_dataset())
    train = df[df["BEDAT"] < SPLIT_DATE]
    test = df[df["BEDAT"] >= SPLIT_DATE]
    X_train = train[NUM_FEATURES + CAT_FEATURES]
    X_test = test[NUM_FEATURES + CAT_FEATURES]
    y_train = train["CO2E_TRUE_KG"].to_numpy()
    y_test = test["CO2E_TRUE_KG"].to_numpy()
    total_true_kg = float(y_test.sum())
    print(f"train lines: {len(train)}   test lines: {len(test)}")
    print(f"total true emissions in test set: {total_true_kg:,.0f} kg CO2e\n")

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("carbonlens-green-ai")

    rows = []
    for name, reg in get_models().items():
        print(f"--- {name}")
        pipe = Pipeline([("prep", make_preprocessor()), ("reg", reg)])

        # 1) measure training cost (repeated, then averaged)
        train_co2, train_kwh, train_sec = measure(
            lambda: pipe.fit(X_train, np.log1p(y_train)), FIT_REPEATS
        )

        # 2) measure prediction cost (repeated, then averaged)
        pred = np.expm1(pipe.predict(X_test))
        pred_co2, pred_kwh, _ = measure(lambda: pipe.predict(X_test), PREDICT_REPEATS)
        pred_co2_per_1000 = pred_co2 / len(test) * 1000  # kg CO2e per 1000 lines

        # 3) accuracy
        acc = score(name, y_test, pred)

        # 4) break-even reduction: own footprint / emissions analysed
        own_kg = train_co2 + pred_co2
        breakeven_pct = 100 * own_kg / total_true_kg

        row = {
            "model": name,
            "median_APE_%": float(acc["median_APE_%"]),
            "total_error_%": float(acc["total_error_%"]),
            "R2_on_log": float(acc["R2_on_log"]),
            "train_seconds": round(train_sec, 3),
            "train_energy_Wh": round(train_kwh * 1000, 6),
            "train_co2_mg": round(train_co2 * 1e6, 4),
            "predict_co2_mg_per_1000_lines": round(pred_co2_per_1000 * 1e6, 5),
            "breakeven_reduction_%": float(f"{breakeven_pct:.3g}"),
        }
        rows.append(row)
        print({k: v for k, v in row.items() if k != "model"})

        with mlflow.start_run(run_name=name):
            mlflow.log_param("model", name)
            mlflow.log_param("country_grid", COUNTRY)
            mlflow.log_param("fit_repeats", FIT_REPEATS)
            for k, v in row.items():
                if k != "model":
                    mlflow.log_metric(k.replace("%", "pct"), float(v))

    results = pd.DataFrame(rows)
    REPORTS.mkdir(exist_ok=True)
    results.to_csv(REPORTS / "green_metrics.csv", index=False)

    # Chart: accuracy (lower error = better) vs training carbon cost
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.scatter(results["train_co2_mg"], results["median_APE_%"], s=80)
    for _, r in results.iterrows():
        ax.annotate(
            r["model"],
            (r["train_co2_mg"], r["median_APE_%"]),
            textcoords="offset points",
            xytext=(6, 6),
        )
    ax.set_xlabel("Training carbon cost per fit (mg CO2e)  - lower is greener")
    ax.set_ylabel("Median error per line (%)  - lower is more accurate")
    ax.set_title("CarbonLens: accuracy vs carbon cost (synthetic data)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(REPORTS / "accuracy_vs_carbon.png", dpi=150)

    print("\nSaved reports/green_metrics.csv and reports/accuracy_vs_carbon.png")
    print("View MLflow runs with:  mlflow ui --backend-store-uri sqlite:///mlflow.db")


if __name__ == "__main__":
    main()
