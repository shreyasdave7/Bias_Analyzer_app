import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder
from fairlearn.metrics import (
    MetricFrame,
    selection_rate,
    demographic_parity_difference,
    equalized_odds_difference,
)

# Title
st.set_page_config(page_title="Fairness Bias Analyzer", layout="centered")
st.title("🔍 AI Fairness Bias Analyzer Tool")
st.markdown("Upload your dataset and explore fairness metrics based on sensitive features.")

# File uploader
uploaded_file = st.file_uploader("📁 Upload a CSV file", type=["csv"])

if uploaded_file:
    df = pd.read_csv(uploaded_file)
    st.success("✅ Data loaded successfully!")
    st.write("### Preview of Data", df.head())

    # Column selection
    target_col = st.selectbox("🎯 Select Target Column (Binary)", df.columns)
    sensitive_col = st.selectbox("🧬 Select Sensitive Attribute", df.columns)

    try:
        # Encode if target is not numeric
        if df[target_col].dtype == object:
            df[target_col] = LabelEncoder().fit_transform(df[target_col])

        y_true = df[target_col].astype(int)
        y_pred = y_true  # In real case, replace with model predictions
        sensitive_feature = df[sensitive_col]

        # Check if binary
        if len(set(y_true.unique())) > 2:
            st.error("❌ Target column must be binary (0/1 or Yes/No).")
        else:
            # Metric Frame
            metric_frame = MetricFrame(
                metrics={"Selection Rate": selection_rate},
                y_true=y_true,
                y_pred=y_pred,
                sensitive_features=sensitive_feature,
            )

            # Fairness metrics
            dpd = demographic_parity_difference(
                y_true=y_true, y_pred=y_pred, sensitive_features=sensitive_feature
            )
            eod = equalized_odds_difference(
                y_true=y_true, y_pred=y_pred, sensitive_features=sensitive_feature
            )

            # Plot
            st.write("### 📊 Selection Rate by Group")
            fig, ax = plt.subplots()
            sns.barplot(
                x=metric_frame.by_group.index,
                y=metric_frame.by_group["Selection Rate"].values,
                ax=ax,
                palette="viridis"
            )
            ax.set_ylabel("Selection Rate")
            ax.set_xlabel("Group")
            st.pyplot(fig)

            # Metrics
            st.write("### 📈 Fairness Metrics")
            st.markdown(f"- **Demographic Parity Difference**: `{dpd:.3f}`")
            st.markdown(f"- **Equalized Odds Difference**: `{eod:.3f}`")

            # Table
            st.write("### 📋 Selection Rate Table")
            st.dataframe(metric_frame.by_group)

    except Exception as e:
        st.error(f"⚠️ Error processing data: {str(e)}")

else:
    st.info("👈 Upload a dataset to begin.")
