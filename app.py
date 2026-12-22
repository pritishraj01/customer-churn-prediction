"""ChurnScope — individual and batch telecom churn prediction."""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="ChurnScope | Customer retention", page_icon="📊", layout="wide")

MODEL_PATH = Path(__file__).with_name("churn_model.joblib")
EXPECTED = [
    "Call Failure", "Complains", "Subscription Length", "Seconds of Use",
    "Frequency of use", "Frequency of SMS", "Distinct Called Numbers",
    "Age Group", "Status", "Customer Value",
]
SOURCE = "https://archive.ics.uci.edu/dataset/563/iranian+churn+dataset"

st.markdown("""
<style>
.stApp { background: #f5f8f7; color: #17332f; }
[data-testid="stHeader"] { background: #f5f8f7; }
[data-testid="stAppViewContainer"] .block-container { max-width: 1180px; padding-top: 2.2rem; padding-bottom: 2rem; }
[data-testid="stVerticalBlockBorderWrapper"] > div { border-radius: 14px; }
[data-testid="stMetric"] { padding: 0.85rem 1rem; border: 1px solid #dce6e1; border-radius: 12px; background: #fff; }
h1,h2,h3,p,label { letter-spacing: -0.015em; }
.hero { background: #123a34; color: #f3faf6; border-radius: 15px; padding: 28px 32px; margin-bottom: 18px; }
.hero h1 { color: #fff; font-size: clamp(1.75rem, 4vw, 2.5rem); padding: 0; margin: 0; }
.hero p { color: #c5ddd5; margin: 0.6rem 0 0; }
.hero .eyebrow { color: #83d6b1; font-size: .77rem; font-weight: 700; letter-spacing: .09em; text-transform: uppercase; margin-bottom: .35rem; }
</style>
<div class="hero"><div class="eyebrow">Telecom retention</div><h1>ChurnScope</h1><p>Identify customers who may leave and prioritize retention outreach.</p></div>
""", unsafe_allow_html=True)


@st.cache_resource
def load_bundle():
    bundle = joblib.load(MODEL_PATH)  # Load only the trusted file saved in your own notebook.
    model = bundle["model"]
    features = list(bundle["features"])
    if len(features) != len(EXPECTED) or set(features) != set(EXPECTED):
        raise ValueError("Saved model does not contain the expected 10 selected features.")
    if list(model.feature_names_in_) != features:
        raise ValueError("Saved feature order does not match the trained model.")
    classes = list(model.classes_)
    if set(classes) != {0, 1}:
        raise ValueError("The model must use binary labels 0 and 1.")
    return model, features, classes.index(1)


def prepare_frame(frame, features):
    """Validate inputs and arrange them in the order used during training."""
    frame = frame.copy()
    frame.columns = frame.columns.str.replace(r"\s+", " ", regex=True).str.strip()
    if frame.columns.duplicated().any():
        raise ValueError("The input contains duplicate column names.")
    missing = [column for column in features if column not in frame.columns]
    if missing:
        raise ValueError("Missing columns: " + ", ".join(missing))
    data = frame[features].apply(pd.to_numeric, errors="raise")
    if data.empty:
        raise ValueError("Enter at least one customer.")
    if not np.isfinite(data.to_numpy(dtype=float)).all() or (data < 0).any().any():
        raise ValueError("All values must be finite, non-negative numbers.")
    for field, allowed in {"Complains": [0, 1], "Status": [1, 2], "Age Group": [1, 2, 3, 4, 5]}.items():
        if not data[field].isin(allowed).all():
            raise ValueError(f"{field} must use one of these codes: {allowed}.")
    for field in features:
        if field != "Customer Value" and (data[field] % 1 != 0).any():
            raise ValueError(f"{field} must contain whole numbers.")
    return data


def predict(frame, model, features, churn_index):
    data = prepare_frame(frame, features)
    labels = model.predict(data)
    scores = model.predict_proba(data)[:, churn_index]
    return labels, scores


if not MODEL_PATH.is_file():
    st.error("Model file missing. Put your downloaded churn_model.joblib beside app.py, then restart the app.")
    st.stop()

try:
    model, features, churn_index = load_bundle()
except Exception as exc:
    st.error(f"Could not load your saved model: {exc}")
    st.info("Check that you saved the final 10-feature model and installed the matching scikit-learn version.")
    st.stop()

st.caption("Educational model based on historical telecom data. Enter usage totals from the observation period before churn, not future information.")
individual, batch, details = st.tabs(["Customer prediction", "Batch prediction", "Model evaluation"])

with individual:
    left, right = st.columns([1.45, 1], gap="large")
    with left:
        with st.container(border=True):
            st.subheader("Customer profile")
            with st.form("single_customer"):
                a, b = st.columns(2)
                with a:
                    status = st.selectbox("Account status", [1, 2], format_func=lambda v: {1: "Active", 2: "Non-active"}[v], help="Status recorded before the future churn event.")
                    complaints = st.selectbox("Has complained?", [0, 1], format_func=lambda v: {0: "No", 1: "Yes"}[v])
                    subscription = st.number_input("Subscription length (months)", min_value=0, value=38, step=1)
                    age_group = st.selectbox("Age group", [1, 2, 3, 4, 5], index=2, format_func=lambda v: f"Group {v}" + (" · younger" if v == 1 else " · older" if v == 5 else ""), help="The dataset uses ordered age categories 1 through 5, not exact ages.")
                    customer_value = st.number_input("Customer value", min_value=0.0, value=197.64, step=1.0, format="%.3f", help="Use the historical customer-value metric calculated in the same way as the training data. This is not a currency field.")
                with b:
                    failures = st.number_input("Call failures", min_value=0, value=8, step=1)
                    seconds = st.number_input("Total call seconds", min_value=0, value=4370, step=1)
                    calls = st.number_input("Total calls", min_value=0, value=71, step=1)
                    sms = st.number_input("Total SMS messages", min_value=0, value=5, step=1)
                    distinct = st.number_input("Distinct called numbers", min_value=0, value=17, step=1)
                submitted = st.form_submit_button("Predict churn", type="primary", use_container_width=True)
            if submitted:
                record = {"Status": status, "Complains": complaints, "Subscription Length": subscription,
                          "Age Group": age_group, "Customer Value": customer_value, "Call Failure": failures,
                          "Seconds of Use": seconds, "Frequency of use": calls, "Frequency of SMS": sms,
                          "Distinct Called Numbers": distinct}
                try:
                    labels, scores = predict(pd.DataFrame([record]), model, features, churn_index)
                    st.session_state["churn_result"] = (int(labels[0]), float(scores[0]))
                except Exception as exc:
                    st.session_state.pop("churn_result", None)
                    st.error(str(exc))
    with right:
        with st.container(border=True):
            st.subheader("Retention assessment")
            result = st.session_state.get("churn_result")
            if result is None:
                st.write("Enter the customer details and select Predict churn to see the assessment.")
                st.caption("The default form values are an example, not a prediction.")
            else:
                label, score = result
                st.metric("Model churn score", f"{score:.1%}")
                st.progress(float(np.clip(score, 0, 1)))
                if label == 1:
                    st.warning("Prediction: likely to churn")
                    st.write("Prioritize a retention review and consider contacting the customer to understand their concerns.")
                else:
                    st.success("Prediction: likely to stay")
                    st.write("Continue routine monitoring and customer support.")
                st.caption("The score is the model’s uncalibrated class-1 estimate, not a guaranteed real-world probability. Do not use the result as the sole basis for decisions.")

with batch:
    st.subheader("Predict across a customer list")
    st.write("Upload a CSV containing the ten model inputs. Extra columns are ignored for predictions and the results preserve the row order. Do not include names, phone numbers or other personal identifiers.")
    sample = [{"Call Failure": 8, "Complains": 0, "Subscription Length": 38, "Seconds of Use": 4370,
               "Frequency of use": 71, "Frequency of SMS": 5, "Distinct Called Numbers": 17,
               "Age Group": 3, "Status": 1, "Customer Value": 197.64}]
    template = pd.DataFrame(sample)[features].to_csv(index=False)
    st.download_button("Download CSV template", template, "churn_input_template.csv", "text/csv")
    uploaded = st.file_uploader("Customer records CSV", type=["csv"])
    if uploaded is not None:
        try:
            frame = pd.read_csv(uploaded)
            if len(frame) > 10000:
                raise ValueError("For this demo, upload at most 10,000 customer rows at a time.")
            labels, scores = predict(frame, model, features, churn_index)
            report = pd.DataFrame({"Row": np.arange(1, len(frame) + 1), "Prediction": np.where(labels == 1, "Churn", "No churn"), "Churn score (%)": (scores * 100).round(2)})
            m1, m2, m3 = st.columns(3)
            m1.metric("Records assessed", len(frame))
            m2.metric("Predicted churn", int((labels == 1).sum()))
            m3.metric("Predicted stay", int((labels == 0).sum()))
            st.dataframe(report, use_container_width=True, hide_index=True)
            st.download_button("Download predictions", report.to_csv(index=False), "churn_predictions.csv", "text/csv", type="primary")
            st.caption("Counts represent model predictions, not observed future outcomes.")
        except Exception as exc:
            st.error(f"Could not analyze CSV: {exc}")

with details:
    st.subheader("Model evaluation")
    st.caption("Reported notebook results on the previously viewed 570-record test split; not a fresh independent test.")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Accuracy", "96.67%")
    m2.metric("Precision", "90.70%")
    m3.metric("Recall", "87.64%")
    m4.metric("F1 score", "89.14%")
    l, r = st.columns([1, 1], gap="large")
    with l:
        with st.container(border=True):
            st.markdown("**Confusion matrix · observed test records**")
            st.dataframe(pd.DataFrame([[473, 8], [11, 78]], index=["Actual stay", "Actual churn"], columns=["Predicted stay", "Predicted churn"]), use_container_width=True)
            st.write("78 of 89 actual churn cases were identified; 11 were missed.")
    with r:
        with st.container(border=True):
            st.markdown("**Training and evaluation**")
            st.write("Random Forest · 250 trees · balanced class weights · 10 input features")
            st.write("Five-fold feature-selection CV F1: 85.54%")
            st.write("Historical dataset from one Iranian telecom provider. Performance on new providers or recent customers has not been established.")
    st.caption(f"Data source: [UCI Iranian Churn dataset]({SOURCE}) (CC BY 4.0). Features summarize an initial nine-month period; churn is observed at the end of month 12.")
