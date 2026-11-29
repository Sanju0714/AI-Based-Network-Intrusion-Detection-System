# Network Intrusion Detection System (NIDS)

An explainable machine-learning based Network Intrusion Detection System built using CICIDS2017 network-flow data. The project uses XGBoost for ATTACK/BENIGN classification, SHAP for local model explainability, and Streamlit for deployment.

## Project Overview

The system processes network-flow records and predicts whether a flow should be classified as **BENIGN** or **ATTACK**.

The deployment application can accept the original CICIDS2017 CSV format, apply the fixed preprocessing pipeline used during model development, transform the data into the production feature set, and run inference through the trained XGBoost model.

For individual network flows, the application provides SHAP-based explanations and a human-readable incident explanation.

## Key Features

- CICIDS2017 network-flow preprocessing
- Fixed 47-feature production inference pipeline
- XGBoost binary classification
- ATTACK and BENIGN probability estimates
- Dataset-level ATTACK/BENIGN prediction summary
- Individual network-flow analysis
- SHAP feature contribution analysis
- SHAP waterfall visualization
- Human-readable incident explanations
- Streamlit deployment interface

## Project Workflow

```text
CICIDS2017 CSV
      |
      v
Data Cleaning & Preprocessing
      |
      v
47 Production Features
      |
      v
XGBoost Classifier
      |
      +--------------------+
      |                    |
      v                    v
Dataset Summary       Individual Flow
                           |
                           v
                      SHAP Analysis
                           |
                           v
                  Incident Explanation
                           |
                           v
                      Streamlit UI
```

## Dataset

The project uses the CICIDS2017 network intrusion detection dataset.

The repository does not include the original large dataset files. Place the required CSV locally before running the application.

## Model

The production classifier is an XGBoost model trained for binary network-flow classification.

The production inference pipeline uses a fixed set of 47 features established during the project's EDA and modeling workflow.

## Explainability

SHAP is used to explain individual model predictions.

For an analyzed flow, the application displays:

- Feature value
- SHAP value
- Absolute SHAP contribution
- Top contributing features
- Local SHAP waterfall plot
- Human-readable explanation

SHAP contributions are treated as model-level explanations and are not interpreted as direct causal evidence.

## Streamlit Application

Run the application from the project root:

```bash
streamlit run app.py
```

The application supports:

1. Uploading a network-flow CSV.
2. Detecting original CICIDS2017-style input.
3. Applying the production preprocessing pipeline.
4. Generating dataset-level ATTACK/BENIGN predictions.
5. Selecting an individual network flow.
6. Generating XGBoost prediction probabilities.
7. Generating SHAP explanations.

## Installation

Create and activate a virtual environment, then install the dependencies:

```bash
pip install -r requirements.txt
```

## Repository Structure

```text
network-intrusion-detection-system/
|
├── app.py
├── README.md
├── requirements.txt
├── .gitignore
|
├── notebooks/
│   ├── 02_Dataset_Understanding.ipynb
│   ├── 03_EDA.ipynb
│   ├── 04_ML_Modeling.ipynb
│   └── 05_Deployment_Streamlit.ipynb
|
└── model_artifacts/
    ├── feature_columns.pkl
    ├── nids_scaler.pkl
    └── xgboost_nids_model.pkl
```

## Validation

The deployment inference pipeline was validated using real network-flow records, including 100 ATTACK records and 100 BENIGN records. The deployment validation correctly classified the tested records in the validation sample.

Individual ATTACK and BENIGN flows were also tested through the Streamlit application, including flows originating from the original CICIDS2017 CSV format.

## Technologies

- Python
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- SHAP
- Matplotlib
- Streamlit
- Joblib
- Jupyter Notebook

## Disclaimer

This project is an academic/portfolio implementation of a network intrusion detection workflow. Predictions are model outputs and should not be treated as definitive evidence of malicious activity without appropriate security investigation and operational validation.
