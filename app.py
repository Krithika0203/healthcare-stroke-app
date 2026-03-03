import streamlit as st
import pickle
import numpy as np

st.set_page_config(page_title="Stroke Risk Predictor", layout="wide")

st.markdown("""
<style>
.stApp {
    background: linear-gradient(to right, #1e3c72, #2a5298);
    color: white;
}
</style>
""", unsafe_allow_html=True)

st.title("🧠 AI Stroke Risk Prediction System")
st.markdown("### Enter Patient Details")

model = pickle.load(open("models/stroke_model.pkl", "rb"))

col1, col2 = st.columns(2)

with col1:
    gender = st.selectbox("Gender", ["Male", "Female", "Other"])
    age = st.slider("Age", 1, 100, 30)
    hypertension = st.selectbox("Hypertension", [0, 1])
    heart_disease = st.selectbox("Heart Disease", [0, 1])
    ever_married = st.selectbox("Ever Married", ["Yes", "No"])

with col2:
    work_type = st.selectbox("Work Type", ["Private", "Self-employed", "Govt_job", "children", "Never_worked"])
    residence = st.selectbox("Residence Type", ["Urban", "Rural"])
    avg_glucose = st.number_input("Average Glucose Level", 50.0, 300.0, 100.0)
    bmi = st.number_input("BMI", 10.0, 60.0, 25.0)
    smoking = st.selectbox("Smoking Status", ["formerly smoked", "never smoked", "smokes", "Unknown"])

if st.button("Predict Stroke Risk"):

    # Encoding manually (must match training)
    gender = {"Male":1,"Female":0,"Other":2}[gender]
    ever_married = {"No":0,"Yes":1}[ever_married]
    work_type = {"Govt_job":0,"Never_worked":1,"Private":2,"Self-employed":3,"children":4}[work_type]
    residence = {"Rural":0,"Urban":1}[residence]
    smoking = {"Unknown":0,"formerly smoked":1,"never smoked":2,"smokes":3}[smoking]

    input_data = np.array([[gender,age,hypertension,heart_disease,
                            ever_married,work_type,residence,
                            avg_glucose,bmi,smoking]])

    prediction = model.predict(input_data)

    if prediction[0] == 1:
        st.error("⚠️ High Risk of Stroke")
    else:
        st.success("✅ Low Risk of Stroke")