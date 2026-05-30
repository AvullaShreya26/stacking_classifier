import streamlit as st
import pandas as pd
import numpy as np
import joblib

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# --------------------------------------------------
# PAGE CONFIG
# --------------------------------------------------

st.set_page_config(
    page_title="Breast Cancer Prediction",
    layout="wide"
)

st.title("🎗️ Breast Cancer Prediction using Stacking Classifier")

# --------------------------------------------------
# LOAD DATASET
# --------------------------------------------------

data = load_breast_cancer()

df = pd.DataFrame(
    data.data,
    columns=data.feature_names
)

df["Target"] = data.target

# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

menu = st.sidebar.selectbox(
    "Select Page",
    [
        "Home",
        "Dataset",
        "EDA",
        "Performance",
        "Prediction"
    ]
)

# --------------------------------------------------
# HOME
# --------------------------------------------------

if menu == "Home":

    st.header("Project Overview")

    st.write("""
    This project predicts Breast Cancer diagnosis using
    a Stacking Classifier.

    Base Learners:
    • Logistic Regression
    • Decision Tree Classifier
    • Random Forest Classifier

    Meta Learner:
    • Logistic Regression

    Target Classes:
    • 0 = Malignant
    • 1 = Benign
    """)

    st.subheader("Dataset Shape")
    st.write(df.shape)

# --------------------------------------------------
# DATASET
# --------------------------------------------------

elif menu == "Dataset":

    st.header("Dataset Preview")

    st.dataframe(df.head())

    st.subheader("Statistical Summary")

    st.dataframe(df.describe())

# --------------------------------------------------
# EDA
# --------------------------------------------------

elif menu == "EDA":

    st.header("Exploratory Data Analysis")

    st.subheader("Class Distribution")

    fig1, ax1 = plt.subplots()

    sns.countplot(
        x="Target",
        data=df,
        ax=ax1
    )

    st.pyplot(fig1)

    st.subheader("Correlation Heatmap")

    fig2, ax2 = plt.subplots(figsize=(12, 10))

    sns.heatmap(
        df.corr(),
        cmap="coolwarm",
        ax=ax2
    )

    st.pyplot(fig2)

# --------------------------------------------------
# PERFORMANCE
# --------------------------------------------------

elif menu == "Performance":

    st.header("Model Performance")

    X = df.drop("Target", axis=1)
    y = df["Target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # Logistic Regression

    lr = LogisticRegression(max_iter=10000)

    lr.fit(X_train, y_train)

    lr_pred = lr.predict(X_test)

    # Decision Tree

    dt = DecisionTreeClassifier(
        random_state=42
    )

    dt.fit(X_train, y_train)

    dt_pred = dt.predict(X_test)

    # Random Forest

    rf = RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )

    rf.fit(X_train, y_train)

    rf_pred = rf.predict(X_test)

    # Stacking Model

    stack_model = joblib.load(
        "stacking_classifier.pkl"
    )

    stack_pred = stack_model.predict(X_test)

    # ----------------------------------

    def get_metrics(y_true, y_pred):

        return [
            accuracy_score(y_true, y_pred),
            precision_score(y_true, y_pred),
            recall_score(y_true, y_pred),
            f1_score(y_true, y_pred)
        ]

    comparison_df = pd.DataFrame({

        "Model":[
            "Logistic Regression",
            "Decision Tree",
            "Random Forest",
            "Stacking Classifier"
        ],

        "Accuracy":[
            get_metrics(y_test, lr_pred)[0],
            get_metrics(y_test, dt_pred)[0],
            get_metrics(y_test, rf_pred)[0],
            get_metrics(y_test, stack_pred)[0]
        ],

        "Precision":[
            get_metrics(y_test, lr_pred)[1],
            get_metrics(y_test, dt_pred)[1],
            get_metrics(y_test, rf_pred)[1],
            get_metrics(y_test, stack_pred)[1]
        ],

        "Recall":[
            get_metrics(y_test, lr_pred)[2],
            get_metrics(y_test, dt_pred)[2],
            get_metrics(y_test, rf_pred)[2],
            get_metrics(y_test, stack_pred)[2]
        ],

        "F1 Score":[
            get_metrics(y_test, lr_pred)[3],
            get_metrics(y_test, dt_pred)[3],
            get_metrics(y_test, rf_pred)[3],
            get_metrics(y_test, stack_pred)[3]
        ]

    })

    st.subheader("Model Comparison")

    st.dataframe(comparison_df)

    # ----------------------------------
    # Comparison Graph
    # ----------------------------------

    st.subheader("Accuracy Comparison")

    fig3, ax3 = plt.subplots()

    ax3.bar(
        comparison_df["Model"],
        comparison_df["Accuracy"]
    )

    ax3.set_ylabel("Accuracy")

    ax3.set_title(
        "Model Accuracy Comparison"
    )

    plt.xticks(rotation=15)

    st.pyplot(fig3)

    # ----------------------------------
    # Metrics
    # ----------------------------------

    accuracy = accuracy_score(
        y_test,
        stack_pred
    )

    precision = precision_score(
        y_test,
        stack_pred
    )

    recall = recall_score(
        y_test,
        stack_pred
    )

    f1 = f1_score(
        y_test,
        stack_pred
    )

    col1, col2 = st.columns(2)

    with col1:

        st.metric(
            "Accuracy",
            round(accuracy, 4)
        )

        st.metric(
            "Precision",
            round(precision, 4)
        )

    with col2:

        st.metric(
            "Recall",
            round(recall, 4)
        )

        st.metric(
            "F1 Score",
            round(f1, 4)
        )

    # ----------------------------------
    # Confusion Matrix
    # ----------------------------------

    st.subheader("Confusion Matrix")

    cm = confusion_matrix(
        y_test,
        stack_pred
    )

    fig4, ax4 = plt.subplots()

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        ax=ax4
    )

    st.pyplot(fig4)

# --------------------------------------------------
# PREDICTION
# --------------------------------------------------

elif menu == "Prediction":

    st.header("CSV Upload Prediction")

    uploaded_file = st.file_uploader(
        "Upload CSV File",
        type=["csv"]
    )

    if uploaded_file is not None:

        input_df = pd.read_csv(
            uploaded_file
        )

        st.subheader(
            "Uploaded Data"
        )

        st.dataframe(
            input_df.head()
        )

        model = joblib.load(
            "stacking_classifier.pkl"
        )

        predictions = model.predict(
            input_df
        )

        result_df = input_df.copy()

        result_df["Prediction"] = np.where(
            predictions == 1,
            "Benign",
            "Malignant"
        )

        st.subheader(
            "Predictions"
        )

        st.dataframe(
            result_df
        )

        csv = result_df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            "Download Predictions",
            csv,
            "predictions.csv",
            "text/csv"
        )