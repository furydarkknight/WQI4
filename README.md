# AquaPredict — Water Potability Research Prototype

[![Python](https://img.shields.io/badge/Python-3.11.9-blue.svg)](https://python.org)
[![Flask](https://img.shields.io/badge/Flask-3.0+-green.svg)](https://flask.palletsprojects.com)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.6.1-orange.svg)](https://scikit-learn.org)
[![Gunicorn](https://img.shields.io/badge/Gunicorn-21.2+-black.svg)](https://gunicorn.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> **Limitation Notice:** Research prototype trained on a public dataset; ~66% accuracy; not a water-safety certification. Never make drinking-water consumption decisions without accredited chemical and microbiological laboratory testing.

## 1. Overview

AquaPredict is a Flask + vanilla-JS web application that screens 9 physicochemical water-quality parameters using a leak-free scikit-learn Random Forest pipeline trained on the public Kaggle *Water Potability* dataset (3,276 samples), paired with deterministic WHO and BIS IS 10500:2012 guideline checks.

For full technical details, see the generated report: [`docs/Water_Potability_Research_Report.pdf`](docs/Water_Potability_Research_Report.pdf).

---

## 2. What the Model Is

- **Artifact:** [`backend/models/water_potability_model.joblib`](backend/models/water_potability_model.joblib) (reproducible via [`backend/train_model.py`](backend/train_model.py))
- **Pipeline:** `SimpleImputer(strategy="median")` &rarr; `RandomForestClassifier(n_estimators=300, max_depth=20, min_samples_leaf=1, random_state=42)`
- **Runtime Environment:** Saved and loaded with `scikit-learn==1.6.1`. The pipeline performs its own median imputation and uses no feature scaler.
- **Input Schema (9 features in exact order):** `ph`, `Hardness`, `Solids`, `Chloramines`, `Sulfate`, `Conductivity`, `Organic_carbon`, `Trihalomethanes`, `Turbidity`. Missing values (`NaN`) are imputed by the pipeline.
- **Output:** Binary class (`1` = potable, `0` = non-potable) with probability `predict_proba(...)[0][1]` at default threshold `0.5`, followed by deterministic WHO/BIS safety-limit checks.

---

## 3. Evaluation Protocol

- **Dataset:** [`backend/data/water_potability.csv`](backend/data/water_potability.csv) (3,276 rows: 1,998 non-potable / 1,278 potable).
- **Split First:** `train_test_split(test_size=0.2, stratify=y, random_state=42)` &rarr; **2,620 training** / **656 held-out test** samples.
- **Leak-Free Preprocessing:** The median imputer (and `StandardScaler` for linear/SVM CV baselines) is fitted strictly on training data only.
- **Single-Use Test Evaluation:** Model hyperparameters are fixed from training-set cross-validation; the held-out test set (`n=656`) is evaluated once.
- **Baseline:** Compared against a majority-class (`most_frequent`) dummy classifier.

---

## 4. Results

All metrics below are computed by [`backend/train_model.py`](backend/train_model.py) and stored in [`backend/models/model_results.json`](backend/models/model_results.json).

### Held-Out Test Set (`n = 656`)

| Metric | Random Forest Pipeline | Majority-Class Baseline |
|---|---:|---:|
| Accuracy | **0.6601** (66.01%) | 0.6098 (60.98%) |
| Balanced Accuracy | **0.5947** | 0.5000 |
| Precision (Potable) | **0.6387** | 0.0000 |
| Recall (Potable) | **0.2969** (29.7%) | 0.0000 |
| F1 (Potable) | **0.4053** | 0.0000 |
| Macro-F1 | **0.5837** | 0.3788 |
| ROC-AUC | **0.6631** | 0.5000 |
| PR-AUC (Potable / Non-Potable) | **0.6030 / 0.7402** | — |

### Confusion Matrix (`n = 656`, rows = true, cols = predicted)

| | Predicted Non-Potable (0) | Predicted Potable (1) |
|---|---:|---:|
| **Actual Non-Potable (0)** | **357** (TN) | **43** (FP) |
| **Actual Potable (1)** | **180** (FN) | **76** (TP) |

**Safety-relevant errors:**
- **Low potable recall (29.7%):** 180 of 256 potable samples are missed (flagged as non-potable).
- **False-potable rate (10.8%):** 43 of 400 non-potable samples are wrongly predicted as potable, which is why deterministic WHO/BIS threshold overrides are retained alongside the ML score.

### Stratified 5-Fold Cross-Validation on Training Set (`n = 2,620`, mean ± sd)

| Model | Accuracy | Balanced Accuracy | Macro-F1 |
|---|---:|---:|---:|
| Random Forest (tuned) | **0.682 ± 0.005** | **0.621 ± 0.010** | **0.615 ± 0.013** |
| Random Forest (default) | 0.672 ± 0.005 | 0.614 ± 0.007 | 0.610 ± 0.009 |
| Extra Trees (default) | 0.671 ± 0.014 | 0.607 ± 0.020 | 0.598 ± 0.026 |
| SVM-RBF (default) | 0.680 ± 0.011 | 0.610 ± 0.014 | 0.598 ± 0.020 |
| Decision Tree (default) | 0.594 ± 0.011 | 0.581 ± 0.010 | 0.579 ± 0.010 |
| Gradient Boosting (default) | 0.642 ± 0.011 | 0.573 ± 0.015 | 0.555 ± 0.021 |
| Logistic Regression (default) | 0.610 ± 0.001 | 0.500 ± 0.000 | 0.379 ± 0.000 |
| Dummy (majority class) | 0.610 ± 0.001 | 0.500 ± 0.000 | 0.379 ± 0.000 |

### 30-Split Robustness & Old-vs-New Model Comparison

- **30-split `StratifiedShuffleSplit(30, test_size=0.2, random_state=1)`:** accuracy **0.671 ± 0.010**, balanced accuracy **0.610 ± 0.012**, ROC-AUC **0.683 ± 0.019**.
- **Old vs. New on the same 656 test rows:** The previous balanced-weight Random Forest (mean imputation + MinMax scaling, archived in `backend/models/legacy/`) scored 0.6509 accuracy and 0.6576 ROC-AUC versus 0.6601 and 0.6631 for the new pipeline. They disagree on 48 rows (new right / old wrong = 27; old right / new wrong = 21; McNemar exact `p = 0.471`; paired bootstrap 95% CI of accuracy difference `[-1.07, +3.05]` percentage points). This difference is **not statistically significant** on a 656-row test set.

---

## 5. Key Limitations

- **~66–67% realistic ceiling:** Across Random Forest, Extra Trees, and SVM-RBF, 5-fold CV and 30-split evaluations cluster around 66–68% accuracy.
- **Weak individual features:** Permutation importance on the test set (macro-F1 drop) shows small signal concentrated in `Sulfate` (`0.0764`) and `ph` (`0.0397`), while several features (`Organic_carbon`, `Conductivity`, `Turbidity`, `Trihalomethanes`) show near-zero or negative permutation importance.
- **Undocumented label provenance:** The public Kaggle dataset does not document the exact laboratory or regulatory procedure used to assign the `Potability` label, and includes no microbiological (coliform/pathogen) indicators.
- **Not a certified safety test:** Suitable only as an educational and research screening prototype.

---

## 6. Note on the Cited Base Paper (Figure 10)

The base paper (Relangi et al., *Scientific Reports* 2026) reports 71.83% accuracy for Random Forest on this dataset after SMOTE oversampling. In Figure 10 of that paper, the SMOTE and MAHAKIL test confusion matrices each total 799 samples (SMOTE: 423 non-potable and 376 potable), where 799 is 20% of `2 × 1,998 = 3,996`, whereas the unmodified-data matrix (Fig. 10a) totals 655 samples and Random Forest achieves `(349 + 86) / 655 = 66.4%`. Although the paper's text states that oversampling was applied to the training set only, the Figure 10 sample counts are consistent with oversampling before the train/test split, which would inflate the reported 71.83%; the authors should clarify this discrepancy.

---

## 7. Quick Start (Local Setup)

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r backend/requirements.txt
gunicorn --chdir backend app:app --workers 2 --threads 4 --timeout 120
```

Open `http://localhost:8000` (or `python backend/app.py` for `http://localhost:5000`).

---

## 8. Raspberry Pi 4B Deployment

### Measured Benchmark (Raspberry Pi 4B, 8 GB, 64-bit Pi OS, Python 3.13)
- **Server config:** `gunicorn --chdir backend app:app --workers 2 --threads 4`
- **Workload:** 200 sequential localhost `POST /api/predict` requests (single-client end-to-end latency including Flask and safety checks)
- **Median latency:** `171.4 ms` | **p95 latency:** `187.0 ms` | **Throughput:** `6.4 req/s`
- **Memory & Thermal:** `~425 MiB` resident memory (upper bound) | CPU temperature `39.9 °C -> 43.8 °C`

### Setup & Systemd Service

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r backend/requirements.txt
```

Example `/etc/systemd/system/aquapredict.service`:

```ini
[Unit]
Description=AquaPredict Flask/Gunicorn Service
After=network.target

[Service]
User=pi
WorkingDirectory=/home/pi/water-quality-predictor
Environment="PATH=/home/pi/water-quality-predictor/.venv/bin"
ExecStart=/home/pi/water-quality-predictor/.venv/bin/gunicorn --chdir backend app:app --workers 2 --threads 4 --bind 0.0.0.0:5000 --timeout 120
Restart=always

[Install]
WantedBy=multi-user.target
```

---

## 9. Render Deployment

Pre-configured via [`render.yaml`](render.yaml) and [`Procfile`](Procfile):
- **Python Version:** `3.11.9` (`PYTHON_VERSION=3.11.9`)
- **Build Command:** `pip install -r backend/requirements.txt`
- **Start Command:** `gunicorn --chdir backend app:app --workers 2 --threads 4 --timeout 120`

---

## 10. Repository Structure

```text
water-quality-predictor/
├── Procfile
├── render.yaml
├── setup_and_run.bat / setup_and_run.sh
├── LICENSE
├── README.md
├── backend/
│   ├── app.py
│   ├── train_model.py
│   ├── requirements.txt
│   ├── data/water_potability.csv
│   ├── legacy/train_model_old.py
│   └── models/
│       ├── water_potability_model.joblib
│       ├── water_potability_model_retrained.joblib
│       ├── model_results.json
│       └── legacy/
├── frontend/index.html
├── docs/
│   ├── build_report.py
│   ├── Water_Potability_Research_Report.pdf
│   └── legacy/
├── notebooks/
│   ├── Water_Potability_Research_Model.ipynb
│   └── legacy/
└── tests/
    └── smoke_test.py
```

---

## 11. Experimental / Unverified Material

Secondary experimental artifacts (the Kenya 4-parameter field sensor model, international CCME datasets/models, and legacy notebooks under `notebooks/legacy/`) are **disabled by default** and excluded from validated metrics because their labels are rule-derived or their upstream provenance and licences are unconfirmed. Setting `ENABLE_EXPERIMENTAL=1` enables the experimental endpoint path with explicit `"Experimental demo - not validated"` labelling.

---

## 12. Credits & Attribution

- **Author:** Yash Singhla (MIT License, see [`LICENSE`](LICENSE))
- **Cited Paper:** Relangi et al., *"Data driven water quality assessment using machine learning and synthetic data generation"*, *Scientific Reports* 16, 25661 (2026). DOI: [10.1038/s41598-026-54560-7](https://doi.org/10.1038/s41598-026-54560-7)
- **Dataset:** Kaggle *Water Potability* by Aditya Kadiwal.
