import json
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import BEST_MODEL_PATH, MODEL_METADATA_PATH, ROC_CURVE_PATH, SHAP_SUMMARY_PATH
from src.data import clean_raw_data, load_raw_data
from src.database import get_recent_predictions, get_risk_summary, init_db
from src.monitoring import get_monitoring_report
from src.predict import predict_customer

st.set_page_config(page_title="Customer Churn Prediction", layout="wide")
init_db()

st.title("Customer Churn Prediction")

tab_predict, tab_overview, tab_models, tab_monitoring = st.tabs(
    ["Predict", "Data Overview", "Models", "Monitoring"]
)

with tab_predict:
    if not BEST_MODEL_PATH.exists():
        st.warning("Model not trained yet. Run: python -m src.train --fast")
    else:
        with st.form("churn_form"):
            c1, c2, c3 = st.columns(3)
            with c1:
                customer_id = st.text_input("Customer ID", value="CUST-2042")
                gender = st.selectbox("Gender", ["Female", "Male"])
                senior = st.selectbox("Senior Citizen", [0, 1])
                partner = st.selectbox("Partner", ["No", "Yes"])
                dependents = st.selectbox("Dependents", ["No", "Yes"])
                tenure = st.slider("Tenure (months)", 0, 72, 6)
            with c2:
                phone = st.selectbox("Phone Service", ["Yes", "No"])
                multiple_lines = st.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])
                internet = st.selectbox("Internet Service", ["Fiber optic", "DSL", "No"])
                online_sec = st.selectbox("Online Security", ["No", "Yes", "No internet service"])
                online_bkp = st.selectbox("Online Backup", ["No", "Yes", "No internet service"])
                device_prot = st.selectbox("Device Protection", ["No", "Yes", "No internet service"])
            with c3:
                tech_support = st.selectbox("Tech Support", ["No", "Yes", "No internet service"])
                stream_tv = st.selectbox("Streaming TV", ["Yes", "No", "No internet service"])
                stream_mov = st.selectbox("Streaming Movies", ["No", "Yes", "No internet service"])
                contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
                paperless = st.selectbox("Paperless Billing", ["Yes", "No"])
                payment = st.selectbox(
                    "Payment Method",
                    ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
                )
            mc, tc = st.columns(2)
            monthly = mc.number_input("Monthly Charges ($)", min_value=0.0, max_value=200.0, value=84.5)
            total = tc.number_input(
                "Total Charges ($)", min_value=0.0, max_value=15000.0, value=round(monthly * max(tenure, 1), 2)
            )
            submitted = st.form_submit_button("Predict", type="primary")

        if submitted:
            payload = {
                "gender": gender,
                "SeniorCitizen": int(senior),
                "Partner": partner,
                "Dependents": dependents,
                "tenure": float(tenure),
                "PhoneService": phone,
                "MultipleLines": multiple_lines,
                "InternetService": internet,
                "OnlineSecurity": online_sec,
                "OnlineBackup": online_bkp,
                "DeviceProtection": device_prot,
                "TechSupport": tech_support,
                "StreamingTV": stream_tv,
                "StreamingMovies": stream_mov,
                "Contract": contract,
                "PaperlessBilling": paperless,
                "PaymentMethod": payment,
                "MonthlyCharges": float(monthly),
                "TotalCharges": float(total),
            }
            res = predict_customer(payload, customer_id=customer_id, include_shap=True, persist_to_db=True)

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Churn Probability", f"{res['churn_probability'] * 100:.1f}%")
            m2.metric("Prediction", res["churn_prediction"])
            m3.metric("Risk Level", res["risk_tier"])
            m4.metric("Model", res["model_name"])
            st.write(f"Suggested action: {res['recommended_action']}")

            if res["top_factors"]:
                factors_df = pd.DataFrame(res["top_factors"]).sort_values("shap_value")
                fig = px.bar(
                    factors_df,
                    x="shap_value",
                    y="feature",
                    orientation="h",
                    color="impact",
                    color_discrete_map={"increases_churn": "#dc2626", "reduces_churn": "#16a34a"},
                    title="Top Feature Impacts (SHAP)",
                )
                st.plotly_chart(fig, use_container_width=True)

with tab_overview:
    raw_df = clean_raw_data(load_raw_data(allow_synthetic=True))
    c1, c2, c3 = st.columns(3)
    c1.metric("Rows", f"{len(raw_df):,}")
    c2.metric("Churn Rate", f"{raw_df['Churn'].mean() * 100:.1f}%")
    c3.metric("Avg Monthly Charge", f"${raw_df['MonthlyCharges'].mean():.2f}")

    col_a, col_b = st.columns(2)
    with col_a:
        by_contract = raw_df.groupby("Contract", as_index=False)["Churn"].mean()
        by_contract["Churn %"] = (by_contract["Churn"] * 100).round(1)
        st.plotly_chart(px.bar(by_contract, x="Contract", y="Churn %", title="Churn by Contract"), use_container_width=True)
    with col_b:
        by_net = raw_df.groupby("InternetService", as_index=False)["Churn"].mean()
        by_net["Churn %"] = (by_net["Churn"] * 100).round(1)
        st.plotly_chart(px.bar(by_net, x="InternetService", y="Churn %", title="Churn by Internet"), use_container_width=True)

    st.plotly_chart(
        px.histogram(
            raw_df,
            x="tenure",
            color=raw_df["Churn"].map({1: "Churned", 0: "Stayed"}),
            nbins=30,
            barmode="overlay",
            title="Tenure Distribution",
        ),
        use_container_width=True,
    )

with tab_models:
    if MODEL_METADATA_PATH.exists():
        meta = json.loads(MODEL_METADATA_PATH.read_text())
        rows = []
        for entry in meta.get("leaderboard", []):
            row = {"Model": entry["model_name"], "Best": "Yes" if entry["is_best"] else ""}
            row.update(entry["metrics"])
            row["Threshold"] = entry["best_threshold"]
            rows.append(row)
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        img_a, img_b = st.columns(2)
        if ROC_CURVE_PATH.exists():
            img_a.image(str(ROC_CURVE_PATH), caption="ROC Curves", use_container_width=True)
        if SHAP_SUMMARY_PATH.exists():
            img_b.image(str(SHAP_SUMMARY_PATH), caption="SHAP Summary", use_container_width=True)
    else:
        st.info("Run python -m src.train --fast first.")

with tab_monitoring:
    report = get_monitoring_report()
    summary = get_risk_summary()

    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Status", report.get("status", "N/A"))
    s2.metric("Predictions", summary["total_predictions"])
    s3.metric("High Risk", summary["risk_tiers"]["High"])
    s4.metric("Avg Risk", f"{summary['avg_churn_probability'] * 100:.1f}%")

    if report.get("feature_drift"):
        st.dataframe(
            pd.DataFrame([{"Feature": k, **v} for k, v in report["feature_drift"].items()]),
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info(report.get("message", "No drift data yet."))

    recent = get_recent_predictions(limit=25)
    if recent:
        st.subheader("Recent Predictions")
        st.dataframe(pd.DataFrame(recent), use_container_width=True, hide_index=True)
