"""
Smoke tests for the AquaPredict Flask API and scikit-learn pipeline.

Run:
  .venv\Scripts\python.exe tests\smoke_test.py
"""

import json
import os
import sys

import joblib
import numpy as np
import pandas as pd

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BACKEND_DIR = os.path.join(ROOT_DIR, "backend")
sys.path.insert(0, BACKEND_DIR)

import app as flask_app  # noqa: E402


def run_smoke_tests():
    client = flask_app.app.test_client()

    # 1. Health endpoint
    res = client.get("/api/health")
    assert res.status_code == 200, f"/api/health failed: {res.status_code}"
    health = res.get_json()
    assert health["status"] == "healthy", f"Unexpected health status: {health}"
    assert health["model_loaded"] is True
    assert health["experimental_enabled"] is False
    assert health["n_samples"] == 3276
    assert abs(health["test_accuracy"] - 0.6601) <= 0.005
    assert abs(health["roc_auc"] - 0.6631) <= 0.005
    print("[PASS] GET /api/health")

    # 2. Model-info endpoint
    res = client.get("/api/model-info")
    assert res.status_code == 200, f"/api/model-info failed: {res.status_code}"
    info = res.get_json()
    assert "test_metrics" in info
    assert "confusion_matrices" in info and "benchmark" in info["confusion_matrices"]
    cm = info["confusion_matrices"]["benchmark"]
    assert cm["tn"] == "357" and cm["fp"] == "43" and cm["fn"] == "180" and cm["tp"] == "76"
    print("[PASS] GET /api/model-info")

    # 3. Direct joblib pipeline comparison on valid 9-parameter sample
    model_path = os.path.join(BACKEND_DIR, "models", "water_potability_model.joblib")
    pipe = joblib.load(model_path)
    features = list(pipe.feature_names_in_)

    valid_sample = {
        "ph": 7.35,
        "Hardness": 185.0,
        "Solids": 185.0,
        "Chloramines": 2.2,
        "Sulfate": 180.0,
        "Conductivity": 340.0,
        "Organic_carbon": 1.5,
        "Trihalomethanes": 35.0,
        "Turbidity": 0.8,
    }

    res = client.post("/api/predict", json=valid_sample)
    assert res.status_code == 200, f"POST /api/predict failed: {res.status_code}"
    pred_data = res.get_json()
    for key in (
        "prediction",
        "label",
        "probability_potable",
        "probability_not_potable",
        "confidence",
        "wqi_score",
        "safety_status",
        "safety_color",
        "model_used",
        "model_accuracy",
        "samples_trained",
        "advice",
        "parameter_warnings",
    ):
        assert key in pred_data, f"Missing response key: {key}"

    df_valid = pd.DataFrame([valid_sample], columns=features)
    expected_prob = round(float(pipe.predict_proba(df_valid)[0][1]) * 100.0, 1)
    assert pred_data["probability_potable"] == expected_prob, (
        f"Mismatch on valid sample: API={pred_data['probability_potable']} vs joblib={expected_prob}"
    )
    print(f"[PASS] POST /api/predict (valid 9-param sample matches joblib: {expected_prob}%)")

    # 4. Missing values (None / NaN) imputed by pipeline
    missing_sample = {
        "ph": None,
        "Hardness": 195.0,
        "Solids": 18000.0,
        "Chloramines": 7.1,
        "Sulfate": None,
        "Conductivity": 420.0,
        "Organic_carbon": 14.0,
        "Trihalomethanes": None,
        "Turbidity": 3.8,
    }
    res = client.post("/api/predict", json=missing_sample)
    assert res.status_code == 200, f"POST /api/predict with missing values failed: {res.status_code}"
    missing_data = res.get_json()

    df_missing = pd.DataFrame(
        [{k: (np.nan if v is None else v) for k, v in missing_sample.items()}],
        columns=features,
    )
    expected_missing_prob = round(float(pipe.predict_proba(df_missing)[0][1]) * 100.0, 1)
    assert missing_data["probability_potable"] == expected_missing_prob, (
        f"Mismatch on missing sample: API={missing_data['probability_potable']} vs joblib={expected_missing_prob}"
    )
    print(f"[PASS] POST /api/predict (missing values imputed by pipeline, matches joblib: {expected_missing_prob}%)")


if __name__ == "__main__":
    run_smoke_tests()
    print("ALL SMOKE TESTS PASSED.")
