import streamlit as st
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

st.set_page_config(page_title="AI Stroke Risk System", layout="wide")

# ----------------- CUSTOM CSS -----------------

st.markdown("""
<style>
.stApp {
    background: linear-gradient(to right, #0f2027, #203a43, #2c5364);
    color: white;
}
.big-title {
    font-size:40px;
    font-weight:bold;
    text-align:center;
    color:#00f2fe;
}
.card {
    padding:20px;
    border-radius:15px;
    background-color: rgba(255,255,255,0.08);
    box-shadow: 0 4px 20px rgba(0,0,0,0.4);
}
</style>
""", unsafe_allow_html=True)

# ----------------- TITLE -----------------

st.markdown('<p class="big-title">🧠 AI Stroke Risk Prediction Dashboard</p>', unsafe_allow_html=True)
st.markdown("### Predict Stroke Risk Using Machine Learning")

# ----------------- LOAD MODEL -----------------

model = pickle.load(open("models/stroke_model.pkl", "rb"))

# ----------------- SIDEBAR -----------------

st.sidebar.header("📋 Patient Information")

gender = st.sidebar.selectbox("Gender", ["Male", "Female", "Other"])
age = st.sidebar.slider("Age", 1, 100, 30)
hypertension = st.sidebar.selectbox("Hypertension", [0, 1])
heart_disease = st.sidebar.selectbox("Heart Disease", [0, 1])
ever_married = st.sidebar.selectbox("Ever Married", ["Yes", "No"])
work_type = st.sidebar.selectbox("Work Type",
                                 ["Private", "Self-employed", "Govt_job", "children", "Never_worked"])
residence = st.sidebar.selectbox("Residence Type", ["Urban", "Rural"])
avg_glucose = st.sidebar.number_input("Average Glucose Level", 50.0, 300.0, 100.0)
bmi = st.sidebar.number_input("BMI", 10.0, 60.0, 25.0)
smoking = st.sidebar.selectbox("Smoking Status",
                               ["formerly smoked", "never smoked", "smokes", "Unknown"])

# ----------------- ENCODING -----------------

def encode_inputs():
    gender_map = {"Male":1,"Female":0,"Other":2}
    married_map = {"No":0,"Yes":1}
    work_map = {"Govt_job":0,"Never_worked":1,"Private":2,"Self-employed":3,"children":4}
    residence_map = {"Rural":0,"Urban":1}
    smoking_map = {"Unknown":0,"formerly smoked":1,"never smoked":2,"smokes":3}

    return np.array([[gender_map[gender], age, hypertension, heart_disease,
                      married_map[ever_married], work_map[work_type],
                      residence_map[residence], avg_glucose, bmi,
                      smoking_map[smoking]]])

# ----------------- PREDICTION -----------------

if st.sidebar.button("🚀 Predict Stroke Risk"):

    input_data = encode_inputs()

    prediction = model.predict(input_data)
    probability = model.predict_proba(input_data)[0][1]

    col1, col2 = st.columns(2)

    with col1:
        st.markdown('<div class="card">', unsafe_allow_html=True)

        if prediction[0] == 1:
            st.error("⚠️ High Risk of Stroke")
        else:
            st.success("✅ Low Risk of Stroke")

        st.metric("Stroke Risk Probability", f"{round(probability*100,2)} %")
        st.markdown('</div>', unsafe_allow_html=True)

    with col2:
        st.markdown('<div class="card">', unsafe_allow_html=True)

        feature_names = ["Gender","Age","Hypertension","Heart Disease",
                         "Ever Married","Work Type","Residence",
                         "Glucose","BMI","Smoking"]

        importances = model.feature_importances_

        fig, ax = plt.subplots()
        ax.barh(feature_names, importances)
        ax.set_title("Feature Importance")
        st.pyplot(fig)

        st.markdown('</div>', unsafe_allow_html=True)

else:
    st.info("👈 Enter patient details in sidebar and click Predict.")