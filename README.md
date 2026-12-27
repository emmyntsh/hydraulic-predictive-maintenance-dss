# Hydraulic Predictive Maintenance Decision Support System (XAI + ML)

An end-to-end **Predictive Maintenance Decision Support System** for diagnosing the health condition of four critical hydraulic system components (**Cooler**, **Valve**, **Pump**, and **Accumulator**) from high-frequency multisensor telemetry.

The system combines **Machine Learning classification**, **Explainable AI (SHAP)** for local and global interpretability, and an **evidence-based Rule Knowledge Base** mapped to international hydraulic standards (**ISO 4413:2010** & **ISO 4406:2021**), delivered through a modular 5-zone **Streamlit** web application.

---

## System Architecture

The application follows a **layered architecture** that decouples UI presentation from validation, inference, explainability, and knowledge-base lookup:

1. **Input & Validation Layer (`src/validation.py`)** — Supports interactive selection from the UCI Hydraulic Systems dataset (`2,205` cycles × `102` engineered statistical features) or single-cycle UTF-8 CSV upload with strict schema, column-order, and finite-numeric validation (no silent auto-imputation).
2. **Preprocessing & Inference Layer (`src/inference.py`)** — Aligns the 102 statistical features against `metadata.json`, applies conditional `StandardScaler` scaling for linear models, runs multiclass condition diagnosis, and records model inference latency separately.
3. **Explainable AI Layer (`src/explainability.py`)** — Generates per-record **Local SHAP** contributions (`TreeExplainer` / `LinearExplainer`) with isolated timing and graceful fallback, alongside precomputed **Global SHAP** feature importance (`shap_global_summary.joblib`).
4. **Rule-Based Knowledge Base (`src/knowledge_base.py`, `data/rules_kb.json`)** — Maps `(component_name, original_label)` predictions to structured maintenance inspection guidance, official technical references, and operational disclaimers with explicit status handling (`DITEMUI`, `TIADA_PERATURAN`, `RALAT_KB`).
5. **Interactive 5-Zone Dashboard (`app.py`)** — Streamlit UI organized into **Zone A (Input)**, **Zone B (Diagnosis)**, **Zone C (Local SHAP)**, **Zone D (Global SHAP)**, and **Zone E (Maintenance Recommendations)** with `@st.cache_resource`, `@st.cache_data`, and `st.session_state` isolation.

---

## Model Performance Summary (Held-Out Test Set — 331 Cycles)

Trained using a leakage-free **70 / 15 / 15 two-stage stratified split** on 102 statistical features (`mean`, `median`, `min`, `max`, `std`, `rms`) extracted across 17 multisensor channels (`PS1–PS6`, `EPS1`, `FS1–FS2`, `TS1–TS4`, `VS1`, `CE`, `CP`, `SE`).

| Component | Active Model | Macro F1 (Test) | Accuracy (Test) | Balanced Accuracy | Inference Latency | Local SHAP Latency |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Cooler** | Random Forest | `0.9970` | `99.70%` | `0.9970` | `26.74 ms` | `0.42 ms` |
| **Pump** | Random Forest | `0.9910` | `99.40%` | `0.9910` | `35.38 ms` | `2.06 ms` |
| **Valve** | Random Forest | `0.9736` | `97.89%` | `0.9707` | `29.26 ms` | `10.45 ms` |
| **Accumulator** | Random Forest | `0.9735` | `97.89%` | `0.9729` | `35.82 ms` | `9.43 ms` |

> *The training pipeline (`notebooks/hydraulic_condition_monitoring_pipeline.ipynb`) is designed for multi-algorithm benchmarking across Logistic Regression, Random Forest, and XGBoost (12 configurations total) via a single configuration toggle (`ACTIVE_ALGORITHMS`).*

---

## Repository Structure

```text
hydraulic-predictive-maintenance-dss/
├── app.py                                                # 5-zone Streamlit web dashboard
├── requirements.txt                                      # Pinned Python dependencies
├── src/
│   ├── validation.py                                     # Strict CSV schema & numeric validation
│   ├── inference.py                                      # Artifact loading, feature alignment & inference
│   ├── explainability.py                                 # Local & global SHAP explainability engine
│   └── knowledge_base.py                                 # Rule-based maintenance lookup engine
├── artifacts/
│   ├── cooler/                                           # model.joblib, metadata.json, shap_global_summary.joblib
│   ├── valve/
│   ├── pump/
│   └── accumulator/
├── data/
│   ├── features_uci.csv                                  # 2,205 cycles × 102 statistical features + cycle_id
│   ├── rules_kb.json                                     # 14 sourced maintenance rules (ISO 4413 / ISO 4406)
│   └── sample_*_{valid,invalid_nan}.csv                  # Sample CSVs for functional & validation testing
├── notebooks/
│   └── hydraulic_condition_monitoring_pipeline.ipynb     # End-to-end CRISP-DM training & export notebook
├── outputs/                                              # Confusion matrices & SHAP plots per component
└── results_summary.json                                  # Structured evaluation metrics & environment log
```

---

## Quick Start

### Run Locally
```bash
git clone https://github.com/emmyntsh/hydraulic-predictive-maintenance-dss.git
cd hydraulic-predictive-maintenance-dss
pip install -r requirements.txt
streamlit run app.py
```

### Deploy on Streamlit Community Cloud
1. Connect this repository on [share.streamlit.io](https://share.streamlit.io).
2. Select branch **`main`** and set **Main file path** to `app.py`.
3. Click **Deploy**.

---

## Tech Stack
- **Language & Data:** Python 3.11+, NumPy, Pandas
- **Machine Learning:** Scikit-learn, XGBoost, Joblib
- **Explainable AI:** SHAP (`TreeExplainer`, `LinearExplainer`)
- **Visualization & UI:** Streamlit, Matplotlib, Seaborn

## Disclaimer
Model predictions, SHAP feature attributions, and rule-based maintenance recommendations are provided strictly as **technical decision support** based on the UCI Hydraulic Systems test-rig dataset (Helwig, Pignanelli & Schütze, 2015) and do not constitute automated repair instructions or proof of physical causality.
