import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt







# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="NIDS — Network Intrusion Detection",
    page_icon="🛡️",
    layout="wide"
)


# ============================================================
# LOAD PRODUCTION ARTIFACTS
# ============================================================

MODEL_PATH = "model_artifacts/xgboost_nids_model.pkl"
SCALER_PATH = "model_artifacts/nids_scaler.pkl"
FEATURE_PATH = "model_artifacts/feature_columns.pkl"


@st.cache_resource
def load_artifacts():

    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    feature_columns = joblib.load(FEATURE_PATH)

    explainer = shap.TreeExplainer(model)

    return model, scaler, feature_columns, explainer


xgb_model, nids_scaler, feature_columns, explainer = load_artifacts()



# ============================================================
# RAW CICIDS2017 PREPROCESSING
# ============================================================

def preprocess_raw_csv(df):
    """
    Convert an original CICIDS2017 CSV into the
    47 production features used by XGBoost.
    """

    df = df.copy()

    # --------------------------------------------------------
    # 1. Clean column names
    # --------------------------------------------------------

    df.columns = df.columns.str.strip()

    # --------------------------------------------------------
    # 2. Remove the 13 redundant features identified in EDA
    # --------------------------------------------------------

    features_to_remove = [
        "Fwd Header Length.1",
        "Subflow Bwd Packets",
        "Subflow Fwd Packets",
        "Avg Fwd Segment Size",
        "Fwd PSH Flags",
        "Bwd Avg Bulk Rate",
        "Bwd Avg Bytes/Bulk",
        "Bwd Avg Packets/Bulk",
        "Bwd PSH Flags",
        "Bwd URG Flags",
        "Fwd Avg Bulk Rate",
        "Fwd Avg Bytes/Bulk",
        "Fwd Avg Packets/Bulk"
    ]

    df = df.drop(
        columns=features_to_remove,
        errors="ignore"
    )

    # --------------------------------------------------------
    # 3. Remove duplicate rows
    # --------------------------------------------------------

    df = df.drop_duplicates(
        ignore_index=True
    )

    # --------------------------------------------------------
    # 4. Convert infinite values to NaN
    # --------------------------------------------------------

    df = df.replace(
        [np.inf, -np.inf],
        np.nan
    )

    # --------------------------------------------------------
    # 5. Remove rows with missing Flow Bytes/s
    #    or Flow Packets/s
    # --------------------------------------------------------

    required_flow_columns = [
        "Flow Bytes/s",
        "Flow Packets/s"
    ]

    missing_flow_columns = [
        col
        for col in required_flow_columns
        if col not in df.columns
    ]

    if missing_flow_columns:
        raise ValueError(
            "Required flow columns missing: "
            + ", ".join(missing_flow_columns)
        )

    df = df.dropna(
        subset=required_flow_columns
    ).reset_index(drop=True)

    # --------------------------------------------------------
    # 6. Remove the 6 correlation-redundant features
    # --------------------------------------------------------

    correlation_redundant_features = [
        "Avg Bwd Segment Size",
        "CWE Flag Count",
        "Subflow Bwd Bytes",
        "Subflow Fwd Bytes",
        "Average Packet Size",
        "ECE Flag Count"
    ]

    df = df.drop(
        columns=correlation_redundant_features,
        errors="ignore"
    )

    # --------------------------------------------------------
    # 7. Remove the next 10 correlation-redundant features
    # --------------------------------------------------------

    correlation_redundant_features_2 = [
        "Total Backward Packets",
        "Fwd IAT Total",
        "Fwd IAT Max",
        "Total Length of Bwd Packets",
        "Idle Max",
        "Idle Min",
        "Packet Length Std",
        "Bwd Packet Length Std",
        "Fwd Packets/s",
        "Fwd Packet Length Std"
    ]

    df = df.drop(
        columns=correlation_redundant_features_2,
        errors="ignore"
    )

    # --------------------------------------------------------
    # 8. Remove final 2 highly correlated features
    # --------------------------------------------------------

    final_correlation_features = [
        "Idle Mean",
        "Bwd Packet Length Mean"
    ]

    df = df.drop(
        columns=final_correlation_features,
        errors="ignore"
    )

    # --------------------------------------------------------
    # 9. Remove physically invalid negative values
    # --------------------------------------------------------

    invalid_features = [
        "Flow Bytes/s",
        "Fwd Header Length",
        "Bwd Header Length",
        "min_seg_size_forward"
    ]

    available_invalid_features = [
        col
        for col in invalid_features
        if col in df.columns
    ]

    if available_invalid_features:

        invalid_mask = (
            df[available_invalid_features] < 0
        ).any(axis=1)

        df = df.loc[
            ~invalid_mask
        ].copy()

    return df.reset_index(drop=True)





# ============================================================
# HEADER
# ============================================================

st.title("🛡️ Network Intrusion Detection System")

st.markdown(
    """
    ### Explainable Network Traffic Analysis

    This application uses a production-trained **XGBoost classifier**
    to detect potentially malicious network traffic and **SHAP**
    to explain individual predictions.
    """
)


# ============================================================
# MODEL STATUS
# ============================================================

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        "Model",
        "XGBoost"
    )

with col2:
    st.metric(
        "Features",
        len(feature_columns)
    )

with col3:
    st.metric(
        "Explainability",
        "SHAP"
    )


st.divider()


# ============================================================
# INPUT SECTION
# ============================================================

st.header("📂 Network Flow Input")

uploaded_file = st.file_uploader(
    "Upload a CSV containing network-flow records",
    type=["csv"]
)

if uploaded_file is not None:

    data = pd.read_csv(uploaded_file)

    st.success(
        f"File loaded successfully — {len(data):,} records found."
    )

    # --------------------------------------------------------
    # Detect whether this is already production-ready data
    # or an original CICIDS2017 CSV
    # --------------------------------------------------------

    production_features_available = all(
        feature in data.columns
        for feature in feature_columns
    )

    # Original CICIDS2017 files contain many additional
    # columns beyond the 47 production features.
    is_raw_cicids = (
        len(data.columns) > len(feature_columns) + 2
    )

    if is_raw_cicids:

        st.info(
            "Original CICIDS2017 format detected. "
            "Applying the production preprocessing pipeline..."
        )

        try:

            original_count = len(data)

            data = preprocess_raw_csv(data)

            st.success(
                f"Preprocessing completed — "
                f"{len(data):,} usable records remain."
            )

        except Exception as e:

            st.error(
                f"Preprocessing failed: {e}"
            )

            st.stop()

    

        # ============================================================
    # DATASET-LEVEL DETECTION SUMMARY
    # ============================================================

    st.divider()
    st.header("📊 Dataset Detection Summary")

    # Use only the 47 production features
    dataset_features = data[feature_columns].copy()

    # Predict the complete dataset in batches
    batch_size = 10000
    dataset_predictions = []

    for start in range(0, len(dataset_features), batch_size):

        batch = dataset_features.iloc[
            start:start + batch_size
        ]

        batch_predictions = xgb_model.predict(batch)

        dataset_predictions.extend(batch_predictions)


    dataset_predictions = np.array(dataset_predictions)

    # Count predictions
    attack_count = int(
        (dataset_predictions == 1).sum()
    )

    benign_count = int(
        (dataset_predictions == 0).sum()
    )

    total_count = len(dataset_predictions)

    attack_percentage = (
        attack_count / total_count * 100
    )

    benign_percentage = (
        benign_count / total_count * 100
    )


    # ------------------------------------------------------------
    # Display summary metrics
    # ------------------------------------------------------------

    summary_col1, summary_col2, summary_col3, summary_col4 = st.columns(4)

    with summary_col1:

        st.metric(
            "Records Analyzed",
            f"{total_count:,}"
        )

    with summary_col2:

        st.metric(
            "ATTACK Records",
            f"{attack_count:,}"
        )

    with summary_col3:

        st.metric(
            "BENIGN Records",
            f"{benign_count:,}"
        )

    with summary_col4:

        st.metric(
            "Attack Rate",
            f"{attack_percentage:.2f}%"
        )


    # ------------------------------------------------------------
    # Prediction distribution
    # ------------------------------------------------------------

    st.subheader("Detection Distribution")

    distribution_df = pd.DataFrame({
        "Class": [
            "BENIGN",
            "ATTACK"
        ],
        "Records": [
            benign_count,
            attack_count
        ]
    })

    st.bar_chart(
        distribution_df.set_index("Class")
    )


    # ------------------------------------------------------------
    # Summary message
    # ------------------------------------------------------------

    if attack_count > 0:

        st.warning(
            f"⚠️ The model detected {attack_count:,} "
            f"potentially malicious network flows "
            f"({attack_percentage:.2f}% of the analyzed dataset)."
        )

    else:

        st.success(
            "✅ No potentially malicious network flows "
            "were detected in the analyzed dataset."
        )





    st.subheader("Dataset Preview")

    st.dataframe(
        data.head(10),
        use_container_width=True
    )

    # --------------------------------------------------------
    # Feature validation
    # --------------------------------------------------------

    missing_features = [
        feature
        for feature in feature_columns
        if feature not in data.columns
    ]

    if missing_features:

        st.error(
            f"Missing {len(missing_features)} required features."
        )

        with st.expander("View missing features"):
            st.write(missing_features)

    else:

        st.success(
            "All 47 production features are available."
        )

        # Select a record
        selected_row = st.number_input(
            "Select network-flow record",
            min_value=0,
            max_value=len(data) - 1,
            value=0,
            step=1
        )

        selected_data = data.iloc[
            selected_row
        ][feature_columns].to_dict()

        analyze_button = st.button(
            "🔍 Analyze Network Flow",
            type="primary"
        )

        if analyze_button:

            # =================================================
            # PREPARE INPUT
            # =================================================

            input_df = pd.DataFrame(
                [selected_data]
            )[feature_columns]


            # =================================================
            # XGBOOST PREDICTION
            # =================================================

            prediction = xgb_model.predict(
                input_df
            )[0]

            probabilities = xgb_model.predict_proba(
                input_df
            )[0]

            attack_index = list(
                xgb_model.classes_
            ).index(1)

            attack_probability = probabilities[
                attack_index
            ]

            benign_probability = 1 - attack_probability

            predicted_label = (
                "ATTACK"
                if prediction == 1
                else "BENIGN"
            )


            # =================================================
            # RESULT
            # =================================================

            st.divider()

            st.header("🚨 Detection Result")

            result_col1, result_col2, result_col3 = st.columns(3)

            with result_col1:

                if predicted_label == "ATTACK":

                    st.error(
                        f"⚠️ {predicted_label}"
                    )

                else:

                    st.success(
                        f"✅ {predicted_label}"
                    )

            with result_col2:

                st.metric(
                    "ATTACK Probability",
                    f"{attack_probability * 100:.4f}%"
                )

            with result_col3:

                st.metric(
                    "BENIGN Probability",
                    f"{benign_probability * 100:.4f}%"
                )


            # =================================================
            # SHAP EXPLANATION
            # =================================================

            st.divider()

            st.header("🔎 Model Explanation")

            shap_values = explainer.shap_values(
                input_df
            )

            shap_values = np.array(
                shap_values
            )[0]


            explanation_df = pd.DataFrame({

                "Feature":
                    feature_columns,

                "Feature Value":
                    input_df.iloc[0].values,

                "SHAP Value":
                    shap_values,

                "Absolute SHAP":
                    np.abs(shap_values)

            })

            explanation_df = (
                explanation_df
                .sort_values(
                    "Absolute SHAP",
                    ascending=False
                )
                .reset_index(drop=True)
            )


            st.subheader(
                "Top Contributing Features"
            )

            st.dataframe(
                explanation_df.head(10),
                use_container_width=True
            )


            # =================================================
            # SHAP WATERFALL
            # =================================================

            st.subheader(
                "Local SHAP Explanation"
            )

            fig = plt.figure(
                figsize=(10, 6)
            )

            shap.plots.waterfall(

                shap.Explanation(

                    values=shap_values,

                    base_values=
                        explainer.expected_value,

                    data=
                        input_df.iloc[0].values,

                    feature_names=
                        feature_columns

                ),

                max_display=15,

                show=False

            )

            st.pyplot(
                fig,
                clear_figure=True
            )


            # =================================================
            # INCIDENT EXPLANATION
            # =================================================

            st.subheader(
                "📝 Incident Explanation"
            )

            top_attack_features = (
                explanation_df[
                    explanation_df["SHAP Value"] > 0
                ]
                .head(5)
                ["Feature"]
                .tolist()
            )


            if predicted_label == "ATTACK":

                feature_text = ", ".join(
                    top_attack_features
                )

                explanation = (

                    f"Potential malicious network activity "
                    f"was detected. The XGBoost model classified "
                    f"this network flow as ATTACK with an estimated "
                    f"probability of "
                    f"{attack_probability * 100:.4f}%. "

                    f"The strongest factors pushing the prediction "
                    f"toward ATTACK were: {feature_text}. "

                    "These features represent model-level "
                    "contributions and should not be interpreted "
                    "as direct causal evidence."

                )

            else:

                explanation = (

                    f"The network flow was classified as BENIGN "
                    f"with an estimated ATTACK probability of "
                    f"{attack_probability * 100:.4f}%. "

                    "The model did not identify sufficient evidence "
                    "to classify this flow as an attack."

                )


            st.info(
                explanation
            )