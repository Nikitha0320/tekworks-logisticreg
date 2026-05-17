import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

st.title("🎓 Student Pass/Fail Prediction")

df = pd.read_csv("dataset.csv")

X = df.drop("Passed", axis=1)
y = df["Passed"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

model = LogisticRegression()
model.fit(X_train, y_train)

st.subheader("Enter Student Details")

study_hours = st.number_input("Study Hours", 0.0, 10.0, 4.0)
attendance = st.number_input("Attendance (%)", 0, 100, 75)
sleep_hours = st.number_input("Sleep Hours", 0.0, 12.0, 7.0)
previous_marks = st.number_input("Previous Marks", 0, 100, 60)
assignments = st.number_input("Assignments Completed", 0, 10, 5)

if st.button("Predict Result"):
    input_data = pd.DataFrame({
        "Study_Hours": [study_hours],
        "Attendance": [attendance],
        "Sleep_Hours": [sleep_hours],
        "Previous_Marks": [previous_marks],
        "Assignments_Completed": [assignments]
    })

    input_scaled = scaler.transform(input_data)
    prediction = model.predict(input_scaled)[0]

    if prediction == 1:
        st.success("Prediction: Student Will Pass")
    else:
        st.error("Prediction: Student May Fail")