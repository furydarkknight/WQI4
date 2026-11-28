"""
Water Quality Prediction API & Unified Web Server (AquaPredict)

Loads the leak-free 9-parameter scikit-learn Pipeline:
  SimpleImputer(strategy='median') -> RandomForestClassifier(n_estimators=300, max_depth=20, random_state=42)
from backend/models/water_potability_model.joblib and reads all evaluation metrics
from backend/models/model_results.json.

Experimental Kenya field sensor and international CCME multi-class modes are disabled
by default and gated behind ENABLE_EXPERIMENTAL=1.
"""

import json
import os
import warnings

import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FRONTEND_DIR = os.path.join(BASE_DIR, "..", "frontend")
MODEL_DIR = os.path.join(BASE_DIR, "models")

ENABLE_EXPERIMENTAL = os.environ.get("ENABLE_EXPERIMENTAL", "0") == "1"

DEFAULT_FEATURES = [
    "ph",
    "Hardness",
    "Solids",
    "Chloramines",
    "Sulfate",
    "Conductivity",
    "Organic_carbon",
    "Trihalomethanes",
    "Turbidity",
]

app = Flask(__name__, static_folder=FRONTEND_DIR, static_url_path="")
CORS(app, origins="*")

# ─────────────────────────────────────────────────────────────────────────────
# Global Model Artifacts
# ─────────────────────────────────────────────────────────────────────────────
potability_model = None
feature_names = list(DEFAULT_FEATURES)
model_results = None
field_model = None


def load_artifacts():
    global potability_model, feature_names, model_results, field_model
    try:
        model_path = os.path.join(MODEL_DIR, "water_potability_model.joblib")
        potability_model = joblib.load(model_path)
        if hasattr(potability_model, "feature_names_in_"):
            feature_names = list(potability_model.feature_names_in_)
        else:
            feature_names = list(DEFAULT_FEATURES)

        results_path = os.path.join(MODEL_DIR, "model_results.json")
        if os.path.exists(results_path):
            with open(results_path, "r", encoding="utf-8") as f:
                model_results = json.load(f)

        if ENABLE_EXPERIMENTAL:
            for candidate in (
                os.path.join(MODEL_DIR, "field_model.pkl"),
                os.path.join(MODEL_DIR, "legacy", "field_model.pkl"),
            ):
                if os.path.exists(candidate):
                    try:
                        field_model = joblib.load(candidate)
                        print(f"[EXPERIMENTAL] Field model loaded from {candidate}")
                    except Exception as fe:
                        print(f"[EXPERIMENTAL] Failed to load field model ({candidate}): {fe}")
                        field_model = None
                    break

        print(f"[OK] Loaded pipeline from {model_path} with features {feature_names}")
        return True
    except Exception as e:
        print(f"[ERROR] Failed to load model artifacts: {e}")
        return False


# ─────────────────────────────────────────────────────────────────────────────
# Authoritative Water Quality Standards
# Verified against WHO Guidelines for Drinking-water Quality (4th ed.) & BIS IS 10500:2012
# ─────────────────────────────────────────────────────────────────────────────
WATER_STANDARDS = {
    "ph": {
        "name": "pH",
        "type": "Health & Operational",
        "acceptable_min": 6.5,
        "acceptable_max": 8.5,
        "who_min": 6.5,
        "who_max": 8.5,
        "severe_min": 5.0,
        "severe_max": 9.5,
        "unit": "",
        "typical_range": "6.5 – 8.5",
        "impact": "Corrosivity (<6.5) or reduced chlorine disinfection (>8.5).",
        "source": "WHO & BIS IS 10500:2012",
        "description": "Acceptable range: 6.5 - 8.5. Water with pH < 6.5 is corrosive; pH > 8.5 reduces chlorine disinfection effectiveness.",
    },
    "Hardness": {
        "name": "Total Hardness (as CaCO3)",
        "type": "Aesthetic & Operational",
        "acceptable_min": 0,
        "acceptable_max": 200,
        "permissible_max": 600,
        "who_min": 0,
        "who_max": 500,
        "unit": "mg/L",
        "typical_range": "47 – 323 mg/L",
        "impact": "Scale formation in pipes and reduced soap lathering.",
        "source": "BIS IS 10500:2012 (WHO has no health-based limit)",
        "description": "Acceptable limit: 200 mg/L; Permissible limit: 600 mg/L. High hardness causes mineral scale encrustation in pipes.",
    },
    "Solids": {
        "name": "Total Dissolved Solids (TDS)",
        "type": "Palatability & Operational",
        "acceptable_min": 0,
        "acceptable_max": 500,
        "permissible_max": 2000,
        "who_min": 0,
        "who_max": 1000,
        "unit": "ppm",
        "typical_range": "320 – 61,227 ppm",
        "impact": "Palatability degradation and gastrointestinal irritation at very high levels.",
        "source": "BIS IS 10500:2012 & WHO Guidelines",
        "description": "Acceptable: 500 ppm; Permissible: 2000 ppm. WHO notes TDS > 1200 ppm is unpalatable.",
    },
    "Chloramines": {
        "name": "Chloramines (as Cl2)",
        "type": "Health-Based Disinfectant Limit",
        "acceptable_min": 0,
        "acceptable_max": 4.0,
        "who_min": 0,
        "who_max": 4.0,
        "severe_max": 8.0,
        "unit": "ppm",
        "typical_range": "0.35 – 13.1 ppm",
        "impact": "Mucous membrane and skin irritation above disinfectant limit.",
        "source": "US EPA MRDL (4.0 ppm) & WHO Guideline (5.0 ppm)",
        "description": "Primary health limit: Max 4.0 ppm (EPA) / 5.0 ppm (WHO). Elevated levels irritate mucous membranes and skin.",
    },
    "Sulfate": {
        "name": "Sulfate (SO4)",
        "type": "Aesthetic & Physiological",
        "acceptable_min": 0,
        "acceptable_max": 200,
        "permissible_max": 400,
        "who_min": 0,
        "who_max": 250,
        "severe_max": 500,
        "unit": "mg/L",
        "typical_range": "129 – 481 mg/L",
        "impact": "Noticeable taste and laxative effect above 500 mg/L.",
        "source": "BIS IS 10500:2012 (WHO taste threshold: 250 mg/L)",
        "description": "Acceptable: 200 mg/L; Permissible: 400 mg/L. Levels exceeding 500 mg/L cause noticeable laxative/digestive distress.",
    },
    "Conductivity": {
        "name": "Electrical Conductivity",
        "type": "Operational Screening Metric",
        "acceptable_min": 0,
        "acceptable_max": 400,
        "permissible_max": 800,
        "who_min": 0,
        "who_max": 400,
        "unit": "µS/cm",
        "typical_range": "181 – 753 µS/cm",
        "impact": "Proxy for total dissolved ionic concentration.",
        "source": "Operational Metric (No mandatory WHO health limit)",
        "description": "Indicator of total dissolved ionic species. Potable tap water typically ranges 100 - 500 µS/cm.",
    },
    "Organic_carbon": {
        "name": "Total Organic Carbon (TOC)",
        "type": "Disinfection Byproduct Precursor",
        "acceptable_min": 0,
        "acceptable_max": 2.0,
        "permissible_max": 5.0,
        "who_min": 0,
        "who_max": 2.0,
        "severe_max": 20.0,
        "unit": "ppm",
        "typical_range": "2.2 – 28.3 ppm",
        "impact": "Precursor that reacts with chlorine to form disinfection byproducts.",
        "source": "EPA D/DBP Benchmark (No direct toxic threshold in WHO)",
        "description": "Operational indicator of organic matter. Natural water typically has < 2 ppm. Reacts with chlorine to form toxic byproducts.",
    },
    "Trihalomethanes": {
        "name": "Total Trihalomethanes (TTHMs)",
        "type": "Health-Based Carcinogen Limit",
        "acceptable_min": 0,
        "acceptable_max": 80.0,
        "permissible_max": 100.0,
        "who_min": 0,
        "who_max": 80.0,
        "severe_max": 120.0,
        "unit": "µg/L",
        "typical_range": "0.7 – 124 µg/L",
        "impact": "Disinfection byproducts linked to chronic health risks above limits.",
        "source": "US EPA Stage 2 DBP Rule (80 µg/L) & WHO (100 µg/L)",
        "description": "Critical cancer risk indicator: Maximum 80 µg/L (EPA) / 100 µg/L (WHO). Disinfection byproducts linked to increased bladder cancer risk.",
    },
    "Turbidity": {
        "name": "Turbidity",
        "type": "Microbiological Barrier Limit",
        "acceptable_min": 0,
        "acceptable_max": 1.0,
        "permissible_max": 5.0,
        "who_min": 0,
        "who_max": 5.0,
        "severe_max": 7.0,
        "unit": "NTU",
        "typical_range": "1.45 – 6.74 NTU",
        "impact": "Suspended particles shield pathogens from disinfection.",
        "source": "WHO Disinfection Standards & BIS IS 10500:2012",
        "description": "Crucial barrier metric: WHO requires < 1.0 NTU for effective pathogen disinfection. High turbidity shields microbes from chlorination.",
    },
}


def evaluate_water_safety(input_values, ml_prob_potable):
    """
    Two-Stage Evaluation & Asymmetric Risk Safety Layer:
    Stage 1: Regulatory Standard Audit (Pass / Caution / Critical Hazard)
    Stage 2: Machine Learning Prediction (with Type II False-Potable Override)
    """
    critical_hazards = []
    operational_cautions = []

    for feat, val in input_values.items():
        if val is None or (isinstance(val, float) and np.isnan(val)) or feat not in WATER_STANDARDS:
            continue

        std = WATER_STANDARDS[feat]
        acc_min = std.get("acceptable_min", 0)
        acc_max = std.get("acceptable_max")
        sev_min = std.get("severe_min", acc_min)
        sev_max = std.get("severe_max", std.get("permissible_max", acc_max))
        perm_max = std.get("permissible_max", acc_max)

        if feat == "ph":
            if val < sev_min:
                critical_hazards.append(f"Severe Acid Hazard: pH={val:.2f} (< {sev_min}) — extreme corrosivity.")
            elif val > sev_max:
                critical_hazards.append(f"Severe Alkaline Hazard: pH={val:.2f} (> {sev_max}) — chemical irritation.")
            elif val < acc_min or val > acc_max:
                operational_cautions.append(f"pH ({val:.2f}) is outside optimal 6.5–8.5 drinking range.")
            continue

        if feat in ["Turbidity", "Trihalomethanes", "Chloramines"]:
            if val > sev_max:
                critical_hazards.append(
                    f"CRITICAL HEALTH HAZARD: {std['name']} ({val:.2f} {std['unit']}) exceeds severe threshold of {sev_max} {std['unit']} ({std['source']})."
                )
            elif val > acc_max:
                operational_cautions.append(
                    f"Guideline Exceedance: {std['name']} ({val:.2f} {std['unit']}) exceeds optimal limit ({acc_max} {std['unit']})."
                )
        else:
            if val > perm_max:
                operational_cautions.append(
                    f"Aesthetic/Operational High: {std['name']} ({val:.2f} {std['unit']}) exceeds permissible limit ({perm_max} {std['unit']})."
                )
            elif val > acc_max:
                operational_cautions.append(
                    f"Elevated {std['name']} ({val:.2f} {std['unit']}) above desirable baseline ({acc_max} {std['unit']})."
                )

    raw_ml_class = 1 if ml_prob_potable >= 50.0 else 0

    if len(critical_hazards) > 0:
        final_prediction = 0
        final_label = "NOT POTABLE (Safety Override)"
        safety_status = "CRITICAL HAZARD"
        safety_color = "#dc2626"
        risk_summary = "CRITICAL OVERRIDE: Severe chemical or microbiological hazard detected. Unsafe for drinking."
    elif raw_ml_class == 1:
        if len(operational_cautions) > 2:
            final_prediction = 1
            final_label = "POTABLE (Conditional)"
            safety_status = "OPERATIONAL CONCERN"
            safety_color = "#eab308"
            risk_summary = "Statistical model predicts potability, but multiple operational parameters are elevated."
        else:
            final_prediction = 1
            final_label = "POTABLE"
            safety_status = "POTABLE BASELINE"
            safety_color = "#16a34a"
            risk_summary = "Statistical model and physicochemical indicators indicate acceptable water potability."
    else:
        final_prediction = 0
        final_label = "NOT POTABLE"
        safety_status = "POOR QUALITY"
        safety_color = "#dc2626"
        risk_summary = "Statistical model predicts non-potable quality. Water treatment is recommended."

    actions = []
    if len(critical_hazards) > 0:
        actions.append("DO NOT DRINK. Severe chemical/microbial exceedance identified.")
        actions.append("Requires advanced purification (RO, Activated Carbon, or Chemical Disinfection).")
        actions.append("Mandatory requirement: Send physical sample to certified laboratory.")
    elif final_prediction == 0:
        actions.append("Water is classified as non-potable. Boiling and multi-stage filtration advised.")
        actions.append("Verify potential sources of organic or mineral runoff with water authorities.")
    else:
        actions.append("Parameters conform to potable baseline standards.")
        actions.append("Periodic microbial validation is strongly advised.")

    return {
        "final_prediction": final_prediction,
        "final_label": final_label,
        "raw_ml_prediction": raw_ml_class,
        "safety_status": safety_status,
        "safety_color": safety_color,
        "critical_hazards": critical_hazards,
        "operational_cautions": operational_cautions,
        "risk_summary": risk_summary,
        "actions": actions,
    }


def _wqi_category(score):
    if score >= 70:
        return {"label": "Higher Potability Score", "color": "#16a34a"}
    if score >= 50:
        return {"label": "Borderline Potability Score", "color": "#d97706"}
    return {"label": "Low Potability Score", "color": "#dc2626"}


def _get_test_metrics():
    if model_results and "test_metrics" in model_results:
        return model_results["test_metrics"]
    return {}


# ─────────────────────────────────────────────────────────────────────────────
# Web Routes
# ─────────────────────────────────────────────────────────────────────────────

@app.route("/")
def serve_index():
    return send_from_directory(FRONTEND_DIR, "index.html")


@app.route("/api/health", methods=["GET"])
def health_check():
    tm = _get_test_metrics()
    acc = tm.get("accuracy")
    auc = tm.get("roc_auc")
    prec = tm.get("precision_potable")
    n_total = model_results.get("n_total", 3276) if model_results else 3276

    return jsonify(
        {
            "status": "healthy" if potability_model is not None else "degraded",
            "pipeline": "leakage-free",
            "model_loaded": potability_model is not None,
            "benchmark_model_loaded": potability_model is not None,
            "field_model_loaded": field_model is not None if ENABLE_EXPERIMENTAL else False,
            "experimental_enabled": ENABLE_EXPERIMENTAL,
            "test_accuracy": acc,
            "roc_auc": auc,
            "n_samples": n_total,
            "total_samples_database": n_total,
            "peak_accuracy": round(acc * 100, 2) if acc is not None else None,
            "peak_precision": round(prec * 100, 2) if prec is not None else None,
            "sklearn_version": model_results.get("sklearn_version") if model_results else None,
        }
    )


@app.route("/api/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()
        if not data:
            return jsonify({"error": "No input parameters provided."}), 400

        mode = data.get("mode", "auto")

        # Experimental Kenya field mode: only active when ENABLE_EXPERIMENTAL=1
        if ENABLE_EXPERIMENTAL and field_model is not None and mode == "field":
            ph_val = float(data.get("pH", data.get("ph", 7.0)))
            tds_val = float(data.get("TDS_ppm", data.get("TDS", data.get("Solids", 300.0))))
            turb_val = float(data.get("Turbidity_NTU", data.get("Turbidity", 1.0)))
            temp_val = float(data.get("Temperature_C", data.get("Temperature", 22.0)))

            features_vector = np.array([[ph_val, tds_val, turb_val, temp_val]])
            prob = field_model.predict_proba(features_vector)[0]
            pred = int(field_model.predict(features_vector)[0])
            prob_safe = float(prob[1]) * 100.0
            prob_unsafe = float(prob[0]) * 100.0

            violations = []
            if ph_val < 6.5 or ph_val > 8.5:
                violations.append(f"pH ({ph_val:.2f}) outside safe range 6.5–8.5")
            if turb_val > 5.0:
                violations.append(f"Turbidity ({turb_val:.2f} NTU) exceeds WHO/BIS permissible limit of 5.0 NTU")
            if tds_val > 2000.0:
                violations.append(f"TDS ({tds_val:.1f} ppm) exceeds maximum permissible limit of 2000 ppm")

            is_safe = (pred == 1) and (len(violations) == 0)
            return jsonify(
                {
                    "experimental_notice": "Experimental demo - not validated",
                    "prediction": 1 if is_safe else 0,
                    "label": "SAFE / POTABLE (Experimental demo - not validated)" if is_safe else "UNSAFE / NOT POTABLE (Experimental demo - not validated)",
                    "raw_ml_prediction": pred,
                    "probability_potable": round(prob_safe, 1),
                    "probability_not_potable": round(prob_unsafe, 1),
                    "ml_probability_potable": round(prob_safe, 1),
                    "ml_probability_not_potable": round(prob_unsafe, 1),
                    "confidence": round(max(prob_safe, prob_unsafe), 1),
                    "wqi_score": round(prob_safe, 1),
                    "wqi_category": _wqi_category(round(prob_safe, 1)),
                    "safety_status": "Experimental demo - not validated",
                    "safety_color": "#16a34a" if is_safe else "#dc2626",
                    "parameter_warnings": violations,
                    "model_used": "Experimental Field Sensor Demo (not validated)",
                    "model_accuracy": "Unverified (rule-derived labels)",
                    "samples_trained": "Experimental demo",
                    "advice": [
                        "Experimental demo - not validated.",
                        "Pathogen-free certified laboratory testing is always advised for drinking water.",
                    ],
                    "disclaimer": "Experimental demo - not validated. Laboratory testing is mandatory for certified drinking safety.",
                }
            )

        if potability_model is None:
            return jsonify({"error": "Model pipeline not loaded."}), 503

        input_dict = {}
        for feat in feature_names:
            val = data.get(feat)
            if val is not None and val != "":
                try:
                    input_dict[feat] = float(val)
                except (ValueError, TypeError):
                    input_dict[feat] = np.nan
            else:
                input_dict[feat] = np.nan

        input_df = pd.DataFrame([input_dict], columns=feature_names)
        probabilities = potability_model.predict_proba(input_df)[0]
        prob_potable = float(probabilities[1]) * 100.0
        prob_not_potable = float(probabilities[0]) * 100.0

        safety_eval = evaluate_water_safety(input_dict, prob_potable)
        wqi_score = round(prob_potable, 1)

        tm = _get_test_metrics()
        acc_pct = f"{tm['accuracy'] * 100:.2f}%" if "accuracy" in tm else "N/A"
        n_total = model_results.get("n_total", 3276) if model_results else 3276

        return jsonify(
            {
                "prediction": safety_eval["final_prediction"],
                "label": safety_eval["final_label"],
                "raw_ml_prediction": safety_eval["raw_ml_prediction"],
                "probability_potable": round(prob_potable, 1),
                "probability_not_potable": round(prob_not_potable, 1),
                "ml_probability_potable": round(prob_potable, 1),
                "ml_probability_not_potable": round(prob_not_potable, 1),
                "confidence": round(max(prob_potable, prob_not_potable), 1),
                "wqi_score": wqi_score,
                "wqi_category": _wqi_category(wqi_score),
                "safety_status": safety_eval["safety_status"],
                "safety_color": safety_eval["safety_color"],
                "critical_hazards": safety_eval["critical_hazards"],
                "operational_cautions": safety_eval["operational_cautions"],
                "parameter_warnings": safety_eval["critical_hazards"] + safety_eval["operational_cautions"],
                "risk_summary": safety_eval["risk_summary"],
                "advice": safety_eval["actions"],
                "model_used": "Random Forest Pipeline (median imputer + RF 300)",
                "model_accuracy": f"{acc_pct} (held-out test, n={model_results.get('n_test', 656) if model_results else 656})",
                "balancing_strategy": "none (median imputation, default 0.5 threshold)",
                "samples_trained": f"{n_total:,} (Kaggle Water Potability)",
                "disclaimer": (
                    "Research prototype trained on a public dataset (~66% accuracy); not a water-safety certification. "
                    "Never make drinking-water safety decisions without accredited chemical and bacteriological testing."
                ),
                "input_values": {
                    k: (round(v, 4) if v is not None and not np.isnan(v) else None)
                    for k, v in input_dict.items()
                },
            }
        )

    except Exception as e:
        return jsonify({"error": f"Prediction execution failed: {str(e)}"}), 500


@app.route("/api/model-info", methods=["GET"])
def model_info():
    if model_results is None:
        return jsonify({"error": "Model metadata unavailable."}), 503

    tm = model_results.get("test_metrics", {})
    cm = tm.get("confusion_matrix", {})
    tn = cm.get("tn", 0)
    fp = cm.get("fp", 0)
    fn = cm.get("fn", 0)
    tp = cm.get("tp", 0)
    specificity = round(tn / (tn + fp), 4) if (tn + fp) > 0 else 0.0

    n_total = model_results.get("n_total", 3276)
    n_test = model_results.get("n_test", 656)

    # Build comparison table from computed 5-fold CV results + held-out test RF
    comparison_dict = {
        "Random Forest Pipeline (held-out test, n=656)": {
            "accuracy": round(tm.get("accuracy", 0) * 100, 2),
            "balanced_accuracy": round(tm.get("balanced_accuracy", 0) * 100, 2),
            "precision": tm.get("precision_potable"),
            "recall": tm.get("recall_potable"),
            "f1_score": tm.get("f1_potable"),
            "macro_f1": tm.get("macro_f1"),
            "auc_roc": tm.get("roc_auc"),
            "brier_score": tm.get("brier_score"),
            "samples": f"{n_total:,}",
            "type": "Active Production Pipeline",
            "confusion_matrix": cm.get("matrix"),
        }
    }

    for row in model_results.get("cv_5fold_train", []):
        comparison_dict[f"{row['model']} (5-fold train CV)"] = {
            "accuracy": round(row["accuracy_mean"] * 100, 2),
            "balanced_accuracy": round(row["balanced_accuracy_mean"] * 100, 2),
            "precision": None,
            "recall": None,
            "f1_score": row["macro_f1_mean"],
            "macro_f1": row["macro_f1_mean"],
            "auc_roc": None,
            "brier_score": None,
            "samples": f"{model_results.get('n_train', 2620):,} (CV)",
            "type": "5-Fold CV Baseline",
        }

    if ENABLE_EXPERIMENTAL:
        comparison_dict["Experimental Field / CCME (not validated)"] = {
            "accuracy": None,
            "precision": None,
            "recall": None,
            "f1_score": None,
            "auc_roc": None,
            "brier_score": None,
            "samples": "Unverified",
            "type": "Experimental demo - not validated",
        }

    best_key = "Random Forest Pipeline (held-out test, n=656)"
    acc_pct = round(tm.get("accuracy", 0) * 100, 2)
    prec_pct = round(tm.get("precision_potable", 0) * 100, 2)
    rec_pct = round(tm.get("recall_potable", 0) * 100, 2)
    spec_pct = round(specificity * 100, 2)

    perm_list = model_results.get("permutation_importance_macro_f1", [])
    imp_fi = model_results.get("impurity_feature_importance", {})

    payload = {
        "best_model": best_key,
        "model_name": model_results.get("model_name"),
        "selected_strategy": "median_imputer_rf300",
        "experimental_enabled": ENABLE_EXPERIMENTAL,
        "peak_accuracy": acc_pct,
        "peak_auc": tm.get("roc_auc"),
        "peak_precision": prec_pct,
        "benchmark_accuracy": acc_pct,
        "benchmark_auc": tm.get("roc_auc"),
        "test_metrics": tm,
        "majority_baseline": model_results.get("majority_baseline"),
        "robustness_30split": model_results.get("robustness_30split"),
        "cv_5fold_train": model_results.get("cv_5fold_train"),
        "comparison_table": comparison_dict,
        "model_comparison": comparison_dict,
        "confusion_matrices": {
            "benchmark": {
                "title": f"Random Forest Pipeline (9 Parameters, n={n_test} held-out test)",
                "samples": f"{n_test} (20% Stratified Held-Out Test Split)",
                "matrix": cm.get("matrix", [[tn, fp], [fn, tp]]),
                "tn": str(tn),
                "fp": str(fp),
                "fn": str(fn),
                "tp": str(tp),
                "accuracy": f"{acc_pct:.2f}%",
                "precision": f"{prec_pct:.2f}%",
                "recall": f"{rec_pct:.2f}%",
                "specificity": f"{spec_pct:.2f}%",
                "balanced_accuracy": f"{tm.get('balanced_accuracy', 0) * 100:.2f}%",
                "macro_f1": f"{tm.get('macro_f1', 0):.4f}",
                "roc_auc": f"{tm.get('roc_auc', 0):.4f}",
            }
        },
        "feature_importance": imp_fi,
        "permutation_importance_macro_f1": perm_list,
        "international_stats": (
            {"notice": "Experimental demo - not validated"} if ENABLE_EXPERIMENTAL else {}
        ),
    }
    return jsonify(payload)


@app.route("/api/dataset-stats", methods=["GET"])
def dataset_stats():
    tm = _get_test_metrics()
    n_total = model_results.get("n_total", 3276) if model_results else 3276
    n_train = model_results.get("n_train", 2620) if model_results else 2620
    n_test = model_results.get("n_test", 656) if model_results else 656
    acc_pct = round(tm.get("accuracy", 0) * 100, 2) if "accuracy" in tm else None
    prec_pct = round(tm.get("precision_potable", 0) * 100, 2) if "precision_potable" in tm else None

    return jsonify(
        {
            "database_name": "Kaggle Water Potability Benchmark (Aditya Kadiwal)",
            "total_samples_database": n_total,
            "benchmark_samples": n_total,
            "n_train": n_train,
            "n_test": n_test,
            "countries_count": 1,
            "countries": ["Public Kaggle Benchmark"],
            "peak_accuracy": acc_pct,
            "peak_precision": prec_pct,
            "peak_auc": tm.get("roc_auc"),
            "benchmark_accuracy": acc_pct,
            "benchmark_auc": tm.get("roc_auc"),
            "experimental_enabled": ENABLE_EXPERIMENTAL,
            "datasets_breakdown": {
                "Kaggle Water Potability Benchmark": n_total,
            },
        }
    )


@app.route("/api/parameters-info", methods=["GET"])
def parameters_info():
    return jsonify(WATER_STANDARDS)


@app.route("/api/sample-data", methods=["GET"])
def sample_data():
    samples = [
        {
            "name": "Municipal Tap Baseline (Low-Risk Profile)",
            "description": "Physicochemical values within WHO and BIS drinking-water guidelines.",
            "ph": 7.35,
            "Hardness": 185.0,
            "Solids": 185.0,
            "Chloramines": 2.2,
            "Sulfate": 180.0,
            "Conductivity": 340.0,
            "Organic_carbon": 1.5,
            "Trihalomethanes": 35.0,
            "Turbidity": 0.8,
        },
        {
            "name": "Contaminated Industrial Runoff (Severe Hazard)",
            "description": "Acidic runoff with elevated dissolved solids and trihalomethanes.",
            "ph": 4.20,
            "Hardness": 310.0,
            "Solids": 2400.0,
            "Chloramines": 11.5,
            "Sulfate": 460.0,
            "Conductivity": 690.0,
            "Organic_carbon": 26.0,
            "Trihalomethanes": 118.0,
            "Turbidity": 7.8,
        },
        {
            "name": "High-Turbidity Surface Water (Microbial Risk)",
            "description": "Turbid water (7.4 NTU > 5.0 permissible limit) which shields pathogens from chlorination.",
            "ph": 7.10,
            "Hardness": 190.0,
            "Solids": 450.0,
            "Chloramines": 2.5,
            "Sulfate": 210.0,
            "Conductivity": 440.0,
            "Organic_carbon": 3.2,
            "Trihalomethanes": 42.0,
            "Turbidity": 7.4,
        },
    ]
    if ENABLE_EXPERIMENTAL:
        samples.append(
            {
                "name": "Experimental demo - not validated (4-param sensor sample)",
                "description": "Experimental demo - not validated.",
                "mode": "field",
                "ph": 7.42,
                "Hardness": 160.0,
                "Solids": 140.0,
                "TDS_ppm": 140.0,
                "Chloramines": 2.0,
                "Sulfate": 150.0,
                "Conductivity": 310.0,
                "Organic_carbon": 1.2,
                "Trihalomethanes": 28.0,
                "Turbidity": 0.45,
                "Turbidity_NTU": 0.45,
                "Temperature_C": 20.1,
            }
        )
    return jsonify(samples)


load_artifacts()

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    print(f"[START] Starting AquaPredict server on port {port}...")
    app.run(host="0.0.0.0", port=port, debug=False)
