"""
CarbonLens - synthetic SAP-style procurement data generator.

Creates simplified versions of these SAP MM tables as CSV files:
    LFA1  vendor master
    MARA  material master (general data)
    MAKT  material descriptions
    EKKO  purchase order header
    EKPO  purchase order items

IMPORTANT: all data is SYNTHETIC. Table/column names are a simplified subset
of SAP and have not been verified against SAP documentation. The emission
factors below are ILLUSTRATIVE PLACEHOLDERS, not real published factors.
Replace them with DEFRA/EPA (or similar) values before reporting any result.

Circularity guard (see DECISIONS.md, Decision 002):
the "true" emissions are written to a SEPARATE file (ground_truth.csv) and are
built from hidden factors (vendor country multiplier + random noise) that the
model will not see as input features.

Run from the project root:
    python src/data_gen/generate_data.py --n-pos 3000 --seed 42
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# 1. Material groups (MATKL) with ILLUSTRATIVE placeholder emission factors.
#    unit        : base unit of measure (MEINS)
#    base_price  : typical price per unit in INR
#    ef          : kg CO2e per unit  (PLACEHOLDER VALUES)
# ---------------------------------------------------------------------------
MATERIAL_GROUPS = {
    "STEEL": {
        "unit": "KG",
        "base_price": 70,
        "ef": 2.0,
        "items": ["Steel rod", "Steel sheet", "Steel pipe", "Steel bracket"],
    },
    "ALUMINIUM": {
        "unit": "KG",
        "base_price": 220,
        "ef": 8.0,
        "items": ["Aluminium sheet", "Aluminium profile", "Aluminium wire"],
    },
    "PLASTIC": {
        "unit": "KG",
        "base_price": 110,
        "ef": 3.0,
        "items": ["PVC granules", "HDPE container", "Polypropylene sheet"],
    },
    "PAPER": {
        "unit": "KG",
        "base_price": 80,
        "ef": 1.2,
        "items": ["A4 paper ream", "Corrugated box", "Packing paper"],
    },
    "ELECTRONIC": {
        "unit": "EA",
        "base_price": 1500,
        "ef": 25.0,
        "items": ["Laptop", "Router", "Monitor", "Keyboard"],
    },
    "CHEMICAL": {
        "unit": "L",
        "base_price": 150,
        "ef": 2.5,
        "items": ["Industrial solvent", "Cleaning chemical", "Lubricant oil"],
    },
    "FOOD": {
        "unit": "KG",
        "base_price": 60,
        "ef": 1.8,
        "items": ["Rice", "Cooking oil", "Sugar", "Packaged snacks"],
    },
    "TEXTILE": {
        "unit": "M",
        "base_price": 200,
        "ef": 6.0,
        "items": ["Cotton fabric", "Polyester fabric", "Uniform cloth"],
    },
    "PACKAGING": {
        "unit": "EA",
        "base_price": 12,
        "ef": 0.15,
        "items": ["Plastic bag", "Cardboard carton", "Bubble wrap roll"],
    },
    "FUEL": {
        "unit": "L",
        "base_price": 95,
        "ef": 2.7,
        "items": ["Diesel", "Petrol", "Industrial fuel oil"],
    },
}

# Hidden vendor-country multipliers: the "true" carbon intensity of supply
# differs by where a vendor operates. The model never receives this column
# as a feature, it only sees the country code (LAND1).
COUNTRIES = {"IN": 1.00, "CN": 1.25, "DE": 0.85, "US": 0.95, "VN": 1.15, "AE": 1.10}
COUNTRY_WEIGHTS = [0.55, 0.15, 0.08, 0.08, 0.07, 0.07]
CITIES = {
    "IN": ["Hyderabad", "Mumbai", "Chennai", "Pune", "Bengaluru"],
    "CN": ["Shanghai", "Shenzhen", "Guangzhou"],
    "DE": ["Munich", "Hamburg"],
    "US": ["Houston", "Chicago"],
    "VN": ["Hanoi", "Ho Chi Minh City"],
    "AE": ["Dubai", "Abu Dhabi"],
}
PLANTS = ["1000", "1100", "1200"]


def make_vendors(rng, n_vendors):
    countries = rng.choice(list(COUNTRIES), size=n_vendors, p=COUNTRY_WEIGHTS)
    rows = []
    for i, land in enumerate(countries, start=1):
        rows.append(
            {
                "LIFNR": f"{100000 + i}",
                "NAME1": f"Vendor {i:03d}",
                "LAND1": land,
                "ORT01": rng.choice(CITIES[land]),
            }
        )
    return pd.DataFrame(rows)


def make_materials(rng, n_per_item=4):
    mara, makt = [], []
    counter = 1
    for matkl, info in MATERIAL_GROUPS.items():
        for item in info["items"]:
            for variant in range(1, n_per_item + 1):
                matnr = f"MAT{counter:05d}"
                mara.append(
                    {
                        "MATNR": matnr,
                        "MATKL": matkl,
                        "MTART": "ROH",
                        "MEINS": info["unit"],
                    }
                )
                makt.append({"MATNR": matnr, "MAKTX": f"{item} grade {variant}"})
                counter += 1
    return pd.DataFrame(mara), pd.DataFrame(makt)


def make_purchase_orders(rng, n_pos, vendors, mara, makt, start, end):
    mat_info = mara.merge(makt, on="MATNR")
    vendor_country = dict(zip(vendors["LIFNR"], vendors["LAND1"]))

    span_days = (pd.Timestamp(end) - pd.Timestamp(start)).days
    ekko_rows, ekpo_rows, truth_rows = [], [], []

    for k in range(1, n_pos + 1):
        ebeln = f"45{k:08d}"
        lifnr = rng.choice(vendors["LIFNR"])
        bedat = pd.Timestamp(start) + pd.Timedelta(
            days=int(rng.integers(0, span_days + 1))
        )
        ekko_rows.append(
            {
                "EBELN": ebeln,
                "LIFNR": lifnr,
                "BEDAT": bedat.date().isoformat(),
                "WAERS": "INR",
                "BUKRS": "1000",
            }
        )

        # slow price inflation over the period (about 6% per year)
        years_in = (bedat - pd.Timestamp(start)).days / 365.0
        inflation = 1.06**years_in

        n_items = int(rng.integers(1, 6))
        picked = mat_info.sample(
            n=n_items, random_state=int(rng.integers(0, 1_000_000))
        )
        for ebelp, (_, m) in enumerate(picked.iterrows(), start=1):
            info = MATERIAL_GROUPS[m["MATKL"]]
            menge = float(np.round(rng.lognormal(mean=4.0, sigma=0.9), 1))
            price = info["base_price"] * inflation * rng.lognormal(0, 0.12)
            netpr = round(price, 2)
            ekpo_rows.append(
                {
                    "EBELN": ebeln,
                    "EBELP": f"{ebelp * 10:05d}",
                    "MATNR": m["MATNR"],
                    "TXZ01": m["MAKTX"],
                    "MENGE": menge,
                    "MEINS": m["MEINS"],
                    "NETPR": netpr,
                    "NETWR": round(menge * netpr, 2),
                    "WERKS": rng.choice(PLANTS),
                    "MATKL": m["MATKL"],
                }
            )
            # hidden ground truth: quantity x factor x vendor-country multiplier x noise
            country_mult = COUNTRIES[vendor_country[lifnr]]
            noise = rng.lognormal(0, 0.15)
            truth_rows.append(
                {
                    "EBELN": ebeln,
                    "EBELP": f"{ebelp * 10:05d}",
                    "CO2E_TRUE_KG": round(menge * info["ef"] * country_mult * noise, 3),
                }
            )

    return pd.DataFrame(ekko_rows), pd.DataFrame(ekpo_rows), pd.DataFrame(truth_rows)


def main():
    parser = argparse.ArgumentParser(description="Generate synthetic SAP-style data")
    parser.add_argument(
        "--n-pos", type=int, default=3000, help="number of purchase orders"
    )
    parser.add_argument("--n-vendors", type=int, default=60)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=str, default="data/raw")
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    vendors = make_vendors(rng, args.n_vendors)
    mara, makt = make_materials(rng)
    ekko, ekpo, truth = make_purchase_orders(
        rng, args.n_pos, vendors, mara, makt, start="2024-01-01", end="2026-11-30"
    )

    # Emission factors are saved as a separate reference table (PLACEHOLDER values).
    factors = pd.DataFrame(
        [
            {"MATKL": k, "UNIT": v["unit"], "EF_KG_CO2E_PER_UNIT": v["ef"]}
            for k, v in MATERIAL_GROUPS.items()
        ]
    )

    for name, df in [
        ("LFA1", vendors),
        ("MARA", mara),
        ("MAKT", makt),
        ("EKKO", ekko),
        ("EKPO", ekpo),
        ("ground_truth", truth),
        ("emission_factors", factors),
    ]:
        df.to_csv(out / f"{name}.csv", index=False)
        print(f"wrote {name}.csv  ({len(df)} rows)")


if __name__ == "__main__":
    main()
