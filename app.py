# app.py — Student Exam Score Predictor
# Run: streamlit run app.py

import pickle
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

st.set_page_config(page_title="Student Score Predictor", page_icon="🎓")

@st.cache_resource
def load_model():
    with open("model.pkl", "rb") as f:
        return pickle.load(f)

@st.cache_data
def load_data():
    return pd.read_csv("dataset.csv")

@st.cache_data
def compute_metrics():
    df = load_data()
    X = df[["Study_Hours_Per_Day","Attendance_Percentage",
            "Previous_Score","Sleep_Hours","Practice_Tests_Done"]]
    y = df["Final_Score"]
    _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = load_model()
    y_pred = model.predict(X_test)
    mae  = mean_absolute_error(y_test, y_pred)
    mse  = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2   = r2_score(y_test, y_pred)
    mape = np.mean(np.abs((y_test - y_pred) / y_test)) * 100
    return {
        "MAE":  round(mae, 2),
        "MSE":  round(mse, 2),
        "RMSE": round(rmse, 2),
        "R2":   round(r2 * 100, 2),
        "MAPE": round(mape, 2),
    }

model   = load_model()
df      = load_data()
metrics = compute_metrics()

# ── Title ─────────────────────────────────────────────────────
st.title("🎓 Student Exam Score Predictor")
st.write("Enter student details below to predict the **Final Exam Score**.")
st.divider()

# ── Inputs ────────────────────────────────────────────────────
study   = st.number_input("📚 Study Hours Per Day",       min_value=1.0, max_value=10.0, value=5.0, step=0.5)
attend  = st.number_input("🏫 Attendance Percentage (%)", min_value=50.0, max_value=100.0, value=80.0, step=1.0)
prev    = st.number_input("📝 Previous Exam Score",       min_value=40.0, max_value=100.0, value=70.0, step=1.0)
sleep   = st.number_input("😴 Sleep Hours Per Day",       min_value=4.0, max_value=10.0, value=7.0, step=0.5)
tests   = st.number_input("✅ Practice Tests Done",       min_value=0, max_value=20, value=5, step=1)
st.divider()

# ── Predict ───────────────────────────────────────────────────
if st.button("🔮 Predict Score", use_container_width=True):
    input_df = pd.DataFrame([[study, attend, prev, sleep, tests]],
                             columns=["Study_Hours_Per_Day","Attendance_Percentage",
                                      "Previous_Score","Sleep_Hours","Practice_Tests_Done"])
    prediction = model.predict(input_df)[0]
    prediction = float(np.clip(prediction, 0, 100))

    st.success(f"### 🏆 Predicted Final Score: **{prediction:.1f} / 100**")

    col1, col2, col3 = st.columns(3)
    if prediction >= 75:
        grade = "Distinction" if prediction >= 85 else "First Class"
    elif prediction >= 60:
        grade = "Second Class"
    else:
        grade = "Pass"

    col1.metric("Grade",       grade)
    col2.metric("Percentage",  f"{prediction:.1f}%")
    col3.metric("Result",      "✅ Pass" if prediction >= 40 else "❌ Fail")

# ── Model Metrics ─────────────────────────────────────────────
with st.expander("📈 Model Metrics"):
    st.write("**Test Set Evaluation (20% data)**")
    st.divider()
    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("MAE",  f"{metrics['MAE']} marks")
    col2.metric("MSE",  f"{metrics['MSE']}")
    col3.metric("RMSE", f"{metrics['RMSE']} marks")
    col4.metric("R²",   f"{metrics['R2']}%")
    col5.metric("MAPE", f"{metrics['MAPE']}%")

# ── Dataset ───────────────────────────────────────────────────
with st.expander("🗂️ View Dataset"):
    st.dataframe(df.head(20), use_container_width=True, hide_index=True)

st.caption("Built with Python · Scikit-learn · Streamlit")
