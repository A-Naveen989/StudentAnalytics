import streamlit as st
from src.predict import predict_student

st.title("🎓 Student Risk Analytics")

st.sidebar.header("Enter Student Data")

raisedhands = st.sidebar.slider("Hands Raised", 0, 100, 20)
resources = st.sidebar.slider("Resources Visited", 0, 100, 30)
announcements = st.sidebar.slider("Announcements Viewed", 0, 50, 10)
discussion = st.sidebar.slider("Discussion Participation", 0, 50, 10)
absence = st.sidebar.selectbox("Absence Level", ["Under-7", "Above-7"])

absence_val = 0 if absence == "Under-7" else 1

input_data = {
    "gender": 1,
    "raisedhands": raisedhands,
    "VisITedResources": resources,
    "AnnouncementsView": announcements,
    "Discussion": discussion,
    "ParentAnsweringSurvey": 1,
    "ParentschoolSatisfaction": 1,
    "StudentAbsenceDays": absence_val
}

if st.button("Predict Risk"):
    pred, prob = predict_student(input_data)

    if pred == 1:
        st.error(f"⚠ Student at Risk\nProbability: {prob:.2f}")
    else:
        st.success(f"✅ Student Safe\nConfidence: {1-prob:.2f}")