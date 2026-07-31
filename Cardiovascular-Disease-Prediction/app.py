import streamlit as st
import joblib
import pandas as pd
model = joblib.load("cardiovascular_disease_model.pkl")
scaler = joblib.load("scaler.pkl")
feature_names = joblib.load("feature_names.pkl")

st.title("Cardiovascular Disease Risk Prediction")

general_health = st.selectbox(
    "General Health",
    ["Poor", "Fair", "Good", "Very Good", "Excellent"]
)

checkup = st.selectbox(
    "Last Health Checkup",
    [
        "Within the past year",
        "Within the past 2 years",
        "Within the past 5 years",
        "5 or more years ago",
        "Never"
    ]
)

exercise = st.selectbox("Exercise", ["Yes", "No"])
skin_cancer = st.selectbox("Skin Cancer", ["Yes", "No"])
other_cancer = st.selectbox("Other Cancer", ["Yes", "No"])
depression = st.selectbox("Depression", ["Yes", "No"])

diabetes = st.selectbox(
    "Diabetes",
    [
        "No",
        "Yes",
        "No, pre-diabetes or borderline diabetes",
        "Yes, but female told only during pregnancy"
    ]
)

arthritis = st.selectbox("Arthritis", ["Yes", "No"])
sex = st.selectbox("Sex", ["Male", "Female"])

age_category = st.selectbox(
    "Age Category",
    [
        "18-24","25-29","30-34","35-39","40-44",
        "45-49","50-54","55-59","60-64",
        "65-69","70-74","75-79","80+"
    ]
)

height = st.number_input("Height (cm)", min_value=50.0, max_value=250.0)
weight = st.number_input("Weight (kg)", min_value=20.0, max_value=300.0)
bmi = st.number_input("BMI", min_value=10.0, max_value=80.0)

smoking_history = st.selectbox("Smoking History", ["Yes", "No"])

alcohol_consumption = st.number_input("Alcohol Consumption")
fruit_consumption = st.number_input("Fruit Consumption")
green_vegetables_consumption = st.number_input("Green Vegetables Consumption")
friedpotato_consumption = st.number_input("Fried Potato Consumption")

predict = st.button("Predict")
health_order = {
    "Poor": 0,
    "Fair": 1,
    "Good": 2,
    "Very Good": 3,
    "Excellent": 4
}

age_order = {
    "18-24": 0,
    "25-29": 1,
    "30-34": 2,
    "35-39": 3,
    "40-44": 4,
    "45-49": 5,
    "50-54": 6,
    "55-59": 7,
    "60-64": 8,
    "65-69": 9,
    "70-74": 10,
    "75-79": 11,
    "80+": 12
}

yes_no = {
    "No": 0,
    "Yes": 1
}

sex_map = {
    "Female": 0,
    "Male": 1
}
if predict:

    health_order = {
        "Poor": 0,
        "Fair": 1,
        "Good": 2,
        "Very Good": 3,
        "Excellent": 4
    }

    age_order = {
        "18-24": 0,
        "25-29": 1,
        "30-34": 2,
        "35-39": 3,
        "40-44": 4,
        "45-49": 5,
        "50-54": 6,
        "55-59": 7,
        "60-64": 8,
        "65-69": 9,
        "70-74": 10,
        "75-79": 11,
        "80+": 12
    }

    yes_no = {
        "No": 0,
        "Yes": 1
    }

    sex_map = {
        "Female": 0,
        "Male": 1
    }

    general_health = health_order[general_health]
    age_category = age_order[age_category]

    exercise = yes_no[exercise]
    skin_cancer = yes_no[skin_cancer]
    other_cancer = yes_no[other_cancer]
    depression = yes_no[depression]
    arthritis = yes_no[arthritis]
    smoking_history = yes_no[smoking_history]
    sex = sex_map[sex]

    input_data = pd.DataFrame({

        "General_Health": [general_health],
        "Exercise": [exercise],
        "Skin_Cancer": [skin_cancer],
        "Other_Cancer": [other_cancer],
        "Depression": [depression],
        "Arthritis": [arthritis],
        "Sex": [sex],
        "Age_Category": [age_category],
        "Height_(cm)": [height],
        "Weight_(kg)": [weight],
        "BMI": [bmi],
        "Smoking_History": [smoking_history],
        "Alcohol_Consumption": [alcohol_consumption],
        "Fruit_Consumption": [fruit_consumption],
        "Green_Vegetables_Consumption": [green_vegetables_consumption],
        "FriedPotato_Consumption": [friedpotato_consumption],

        "Checkup_Within the past 2 years": [1 if checkup == "Within the past 2 years" else 0],
        "Checkup_Within the past 5 years": [1 if checkup == "Within the past 5 years" else 0],
        "Checkup_Within the past year": [1 if checkup == "Within the past year" else 0],
        "Checkup_Never": [1 if checkup == "Never" else 0],

        "Diabetes_No, pre-diabetes or borderline diabetes": [
            1 if diabetes == "No, pre-diabetes or borderline diabetes" else 0
        ],
        "Diabetes_Yes": [
            1 if diabetes == "Yes" else 0
        ],
        "Diabetes_Yes, but female told only during pregnancy": [
            1 if diabetes == "Yes, but female told only during pregnancy" else 0
        ]
    })
    input_data = input_data.reindex(columns=feature_names, fill_value=0)

    input_scaled = scaler.transform(input_data)

    prediction = model.predict(input_scaled)
    probability = model.predict_proba(input_scaled)[0][1]

    if prediction[0] == 1:
        st.error("High Risk of Cardiovascular Disease")
        st.write(f"Risk Probability: {probability:.2%}")
    else:
        st.success("Low Risk of Cardiovascular Disease")
        st.write(f"Risk Probability: {probability:.2%}")