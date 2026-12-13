import streamlit as st
from main import pipeline, predict

st.set_page_config(
    page_title="Cardiovascular Disease Classification",
    page_icon="❤️",
    layout="centered",
)

st.title("Cardiovascular Disease Risk Prediction")
st.markdown(
    "Enter patient measurements and lifestyle indicators below to estimate "
    "cardiovascular disease risk using the trained deep learning model."
)

LEVEL_LABELS = {
    1: "1 - Normal",
    2: "2 - Above Normal",
    3: "3 - Well Above Normal",
}

with st.form("patient_form"):
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Demographics & Vitals")
        age = st.number_input("Age (years)", min_value=1, max_value=120, value=50, step=1)
        gender = st.selectbox(
            "Gender",
            options=[0, 1],
            format_func=lambda x: "Female" if x == 0 else "Male",
        )
        height = st.number_input("Height (cm)", min_value=50.0, max_value=250.0, value=168.0, step=1.0)
        weight = st.number_input("Weight (kg)", min_value=20.0, max_value=300.0, value=70.0, step=0.5)

    with col2:
        st.subheader("Clinical & Lifestyle")
        ap_hi = st.number_input(
            "Systolic Blood Pressure (ap_hi, mmHg)",
            min_value=50,
            max_value=260,
            value=120,
            step=1,
        )
        ap_lo = st.number_input(
            "Diastolic Blood Pressure (ap_lo, mmHg)",
            min_value=30,
            max_value=200,
            value=80,
            step=1,
        )
        cholesterol = st.selectbox(
            "Cholesterol Level",
            options=[1, 2, 3],
            format_func=LEVEL_LABELS.get,
        )
        gluc = st.selectbox(
            "Glucose Level",
            options=[1, 2, 3],
            format_func=LEVEL_LABELS.get,
        )

    st.subheader("Lifestyle Factors")
    lc1, lc2, lc3 = st.columns(3)
    with lc1:
        smoke = st.checkbox("Smoker", value=False)
    with lc2:
        alco = st.checkbox("Alcohol Intake", value=False)
    with lc3:
        active = st.checkbox("Physically Active", value=True)

    submitted = st.form_submit_button("Predict Risk", use_container_width=True)

if submitted:
    if ap_hi <= ap_lo:
        st.error("Systolic blood pressure (ap_hi) must be greater than diastolic blood pressure (ap_lo).")
    else:
        form_input = {
            "age": age,
            "gender": gender,
            "height": height,
            "weight": weight,
            "ap_hi": ap_hi,
            "ap_lo": ap_lo,
            "cholesterol": cholesterol,
            "gluc": gluc,
            "smoke": int(smoke),
            "alco": int(alco),
            "active": int(active),
        }
        try:
            model_input = pipeline(form_input)
            result = predict(model_input)
        except ValueError as err:
            st.error(f"Invalid input: {err}")
        else:
            prob = result["probability"]
            label = result["label"]

            st.divider()
            st.subheader("Prediction Result")
            st.metric("Estimated Risk Probability", f"{prob:.1%}")

            if label == 1:
                st.error("Prediction: **High Risk** (Cardiovascular Disease Positive")
            else:
                st.success("Prediction: **Low Risk** (Cardiovascular Disease Negative")
