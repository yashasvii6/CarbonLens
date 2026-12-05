import numpy as np
import pandas as pd
import pytest

from src.api.predictor import build_features, predict_line
from src.models.train_baseline import CAT_FEATURES, NUM_FEATURES, add_features

FACTORS = {"STEEL": {"unit": "KG", "ef": 2.0}, "PACKAGING": {"unit": "EA", "ef": 0.15}}
LINE = {
    "MATKL": "STEEL",
    "MEINS": "KG",
    "MENGE": 500.0,
    "NETPR": 75.0,
    "LAND1": "IN",
    "WERKS": "1000",
    "month": 6,
}


def test_api_features_match_training_features():
    """The API must build features exactly like the training code does."""
    train_df = pd.DataFrame(
        [
            {
                "BEDAT": pd.Timestamp("2025-06-15"),
                "MENGE": 500.0,
                "NETPR": 75.0,
                "NETWR": 500.0 * 75.0,
                "EF_KG_CO2E_PER_UNIT": 2.0,
                "MATKL": "STEEL",
                "MEINS": "KG",
                "LAND1": "IN",
                "WERKS": "1000",
            }
        ]
    )
    expected = add_features(train_df)[NUM_FEATURES + CAT_FEATURES]
    got, _ = build_features(LINE, FACTORS)
    pd.testing.assert_frame_equal(
        expected.reset_index(drop=True), got, check_dtype=False
    )


def test_rejects_unknown_material():
    with pytest.raises(ValueError):
        build_features({**LINE, "MATKL": "GOLD"}, FACTORS)


def test_rejects_wrong_unit():
    with pytest.raises(ValueError):
        build_features({**LINE, "MEINS": "EA"}, FACTORS)


def test_rejects_bad_quantity_and_month():
    with pytest.raises(ValueError):
        build_features({**LINE, "MENGE": 0}, FACTORS)
    with pytest.raises(ValueError):
        build_features({**LINE, "month": 13}, FACTORS)


def test_predict_line_converts_log_prediction_back():
    class Dummy:
        def predict(self, X):
            return np.array([np.log1p(1234.5)])

    artifact = {"pipeline": Dummy(), "factors": FACTORS, "model_name": "dummy"}
    out = predict_line(LINE, artifact)
    assert out["co2e_kg"] == pytest.approx(1234.5, rel=1e-3)
    assert out["quantity_based_estimate_kg"] == pytest.approx(1000.0)
    assert out["model"] == "dummy"
