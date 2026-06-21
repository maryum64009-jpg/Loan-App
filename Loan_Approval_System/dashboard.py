import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt


st.title("📊 Loan Approval Model Comparison Dashboard")


# Model results data

data = {

    "Model":[
        "Logistic Regression",
        "Decision Tree",
        "SVM",
        "Random Forest",
        "Gradient Boosting"
    ],


    "Accuracy":[
        0.80,
        0.75,
        0.82,
        0.85,
        0.84
    ],


    "Precision":[
        0.78,
        0.74,
        0.81,
        0.86,
        0.83
    ],


    "Recall":[
        0.79,
        0.72,
        0.80,
        0.85,
        0.82
    ],


    "F1 Score":[
        0.78,
        0.73,
        0.80,
        0.85,
        0.82
    ]

}


df = pd.DataFrame(data)



st.subheader("Model Performance Table")

st.dataframe(df)



# Accuracy Chart

st.subheader("Accuracy Comparison")


fig, ax = plt.subplots()

ax.bar(
    df["Model"],
    df["Accuracy"]
)


plt.xticks(
    rotation=45
)


st.pyplot(fig)



# F1 Score Chart


st.subheader("F1 Score Comparison")


fig2, ax2 = plt.subplots()


ax2.bar(
    df["Model"],
    df["F1 Score"]
)


plt.xticks(
    rotation=45
)


st.pyplot(fig2)



# Best model

best = df.loc[
    df["Accuracy"].idxmax()
]


st.success(
    f"Best Performing Model: {best['Model']}"
)