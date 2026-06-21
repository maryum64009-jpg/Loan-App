import streamlit as st
import pandas as pd
import joblib


# Load trained model

pipeline = joblib.load(
    "loan_prediction_pipeline.pkl"
)


model = pipeline["model"]

scaler = pipeline["scaler"]


st.title("🏦 Loan Approval Prediction System")


st.write(
    "Enter applicant details to predict loan approval"
)


# User Inputs


gender = st.selectbox(
    "Gender",
    ["Male", "Female"]
)


married = st.selectbox(
    "Married",
    ["Yes", "No"]
)


education = st.selectbox(
    "Education",
    ["Graduate", "Not Graduate"]
)


self_employed = st.selectbox(
    "Self Employed",
    ["Yes", "No"]
)


income = st.number_input(
    "Applicant Income",
    min_value=0
)


loan_amount = st.number_input(
    "Loan Amount",
    min_value=0
)


credit_history = st.selectbox(
    "Credit History",
    [1,0]
)


property_area = st.selectbox(
    "Property Area",
    ["Urban","Rural","Semiurban"]
)



# Prediction Button


if st.button("Predict Loan"):


    # Convert input into numbers


    input_data = pd.DataFrame({

        "Gender":[
            1 if gender=="Male" else 0
        ],

        "Married":[
            1 if married=="Yes" else 0
        ],

        "Education":[
            1 if education=="Graduate" else 0
        ],

        "Self_Employed":[
            1 if self_employed=="Yes" else 0
        ],

        "ApplicantIncome":[
            income
        ],

        "LoanAmount":[
            loan_amount
        ],

        "Credit_History":[
            credit_history
        ],

        "Property_Area":[
            1 if property_area=="Urban"
            else 2 if property_area=="Semiurban"
            else 0
        ]

    })


    input_data = scaler.transform(input_data)


    prediction = model.predict(input_data)


    if prediction[0] == 1:

        st.success(
            "✅ Loan Approved"
        )

    else:

        st.error(
            "❌ Loan Rejected"
        )