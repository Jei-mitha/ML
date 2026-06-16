import streamlit as st
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

# ── Load and Train Model ──────────────────────
df = pd.read_csv("heart.csv")

X = df.drop('target', axis=1)
y = df['target']

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42)

model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

# ── App UI ────────────────────────────────────
st.title("❤️ Heart Disease Prediction App")
st.write("Enter patient details below to predict heart disease risk.")

st.sidebar.header("Patient Input Parameters")

def user_input():
    age = st.sidebar.slider("Age", 20, 80, 50)
    sex = st.sidebar.selectbox("Sex", [0, 1],
          format_func=lambda x: "Female" if x == 0 else "Male")
    cp = st.sidebar.selectbox("Chest Pain Type (0-3)", [0, 1, 2, 3])
    trestbps = st.sidebar.slider("Resting Blood Pressure", 80, 200, 120)
    chol = st.sidebar.slider("Cholesterol", 100, 600, 200)
    fbs = st.sidebar.selectbox("Fasting Blood Sugar > 120?",
          [0, 1], format_func=lambda x: "No" if x == 0 else "Yes")
    restecg = st.sidebar.selectbox("Resting ECG (0-2)", [0, 1, 2])
    thalach = st.sidebar.slider("Max Heart Rate", 60, 220, 150)
    exang = st.sidebar.selectbox("Exercise Induced Angina?",
            [0, 1], format_func=lambda x: "No" if x == 0 else "Yes")
    oldpeak = st.sidebar.slider("ST Depression (oldpeak)", 0.0, 6.0, 1.0)
    slope = st.sidebar.selectbox("Slope of ST (0-2)", [0, 1, 2])
    ca = st.sidebar.selectbox("Major Vessels (0-4)", [0, 1, 2, 3, 4])
    thal = st.sidebar.selectbox("Thal (0-3)", [0, 1, 2, 3])

    data = {
        'age': age, 'sex': sex, 'cp': cp,
        'trestbps': trestbps, 'chol': chol, 'fbs': fbs,
        'restecg': restecg, 'thalach': thalach, 'exang': exang,
        'oldpeak': oldpeak, 'slope': slope, 'ca': ca, 'thal': thal
    }
    return pd.DataFrame(data, index=[0])

input_df = user_input()

# ── Show Input ────────────────────────────────
st.subheader("Patient Parameters")
st.write(input_df)

# ── Predict ───────────────────────────────────
input_scaled = scaler.transform(input_df)
prediction = model.predict(input_scaled)
probability = model.predict_proba(input_scaled)

st.subheader("Prediction Result")

if prediction[0] == 1:
    st.error("⚠️ HIGH RISK: This patient is likely to have Heart Disease")
else:
    st.success("✅ LOW RISK: This patient is unlikely to have Heart Disease")

st.subheader("Prediction Probability")
col1, col2 = st.columns(2)
col1.metric("No Disease Probability",
            f"{probability[0][0]*100:.1f}%")
col2.metric("Disease Probability",
            f"{probability[0][1]*100:.1f}%")