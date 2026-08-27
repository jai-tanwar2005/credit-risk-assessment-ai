"""
Credit Risk Assessment — Streamlit Dashboard
Run (backend must be running): streamlit run frontend/streamlit_app.py
"""
import pandas as pd
import plotly.express as px
import requests
import streamlit as st

API_BASE = "http://127.0.0.1:8000"

st.set_page_config(page_title="Credit Risk Assessment", page_icon="🏦", layout="wide")
st.title("🏦 Credit Risk Assessment Dashboard")
st.caption("ML + Explainable AI + GenAI + RAG — powered by FastAPI backend")

with st.sidebar:
    st.header("System Status")
    try:
        health = requests.get(f"{API_BASE}/health", timeout=3).json()
        st.success(f"Backend online ({health['time'][:19]} UTC)")
    except Exception:
        st.error("Backend not reachable. Start it with:\n\nuvicorn backend.main:app --port 8000")

tab1, tab2, tab3 = st.tabs(["📋 New Loan Application", "📊 History", "💬 Policy Chatbot"])

with tab1:
    st.subheader("Customer Loan Application")
    col1, col2, col3 = st.columns(3)
    with col1:
        customer_name = st.text_input("Customer Name", "Rahul Sharma")
        age = st.number_input("Age", min_value=18, max_value=100, value=28)
        sex = st.selectbox("Sex", ["male", "female"])
        job = st.selectbox("Job Category", options=[0, 1, 2, 3],
                            format_func=lambda x: {0: "0 - Unemployed/unskilled", 1: "1 - Unskilled resident",
                                                    2: "2 - Skilled", 3: "3 - Highly skilled"}[x], index=2)
    with col2:
        housing = st.selectbox("Housing", ["own", "rent", "free"])
        saving_accounts = st.selectbox("Saving Accounts", ["none", "little", "moderate", "quite rich", "rich"], index=1)
        checking_account = st.selectbox("Checking Account", ["none", "little", "moderate", "rich"], index=1)
    with col3:
        credit_amount = st.number_input("Loan Amount Requested", min_value=100, value=12000, step=100)
        duration_months = st.number_input("Duration (months)", min_value=1, value=24)
        purpose = st.selectbox("Purpose", ["car", "radio/TV", "furniture/equipment", "domestic appliances",
                                            "repairs", "education", "business", "vacation/others"])

    if st.button("🔍 Assess Risk", type="primary"):
        payload = {"age": age, "sex": sex, "job": job, "housing": housing, "saving_accounts": saving_accounts,
                   "checking_account": checking_account, "credit_amount": credit_amount,
                   "duration_months": duration_months, "purpose": purpose, "customer_name": customer_name}
        try:
            resp = requests.post(f"{API_BASE}/explain", json=payload, timeout=20)
            resp.raise_for_status()
            result = resp.json()
        except Exception as e:
            st.error(f"Request failed: {e}")
            result = None

        if result:
            st.divider()
            decision, proba = result["decision"], result["risk_probability"]
            c1, c2 = st.columns([1, 2])
            with c1:
                st.success(f"### ✅ {decision}") if decision == "Approve" else st.error(f"### ❌ {decision}")
                st.metric("Risk Probability", f"{proba:.1%}")
            with c2:
                st.markdown("**AI Explanation**")
                st.info(result["explanation"])
                st.caption(f"Explanation source: `{result['source']}`")

            st.markdown("#### Why this decision? (SHAP feature impact)")
            reasons_df = pd.DataFrame(result["top_reasons"])
            reasons_df["abs_impact"] = reasons_df["impact"].abs()
            reasons_df = reasons_df.sort_values("abs_impact")
            fig = px.bar(reasons_df, x="impact", y="feature", orientation="h", color="direction",
                         color_discrete_map={"increases risk": "#e74c3c", "decreases risk": "#2ecc71"})
            st.plotly_chart(fig, use_container_width=True)

with tab2:
    st.subheader("Past Predictions")
    try:
        stats = requests.get(f"{API_BASE}/stats", timeout=5).json()
        s1, s2, s3, s4 = st.columns(4)
        s1.metric("Total", stats["total"])
        s2.metric("Approved", stats["approved"])
        s3.metric("Rejected", stats["rejected"])
        s4.metric("Avg Risk", f"{stats['avg_risk_probability']:.1%}")
    except Exception:
        pass
    if st.button("🔄 Refresh"):
        st.rerun()
    try:
        hist = requests.get(f"{API_BASE}/history", timeout=5).json()
        if hist["count"] == 0:
            st.info("No predictions yet.")
        else:
            rows = [{"Time": r["created_at"][:19], "Customer": r["customer_name"], "Amount": r["credit_amount"],
                     "Decision": r["decision"], "Risk %": f"{r['risk_probability']:.1%}"} for r in hist["records"]]
            st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    except Exception as e:
        st.error(f"Could not load history: {e}")

with tab3:
    st.subheader("Ask about loan policies")
    question = st.text_input("Your question", placeholder="e.g. What is the minimum credit score needed?")
    if st.button("Ask") and question:
        try:
            resp = requests.post(f"{API_BASE}/chat", json={"question": question}, timeout=15)
            result = resp.json()
            st.info(result["answer"])
            st.caption(f"Source: `{result['source']}`")
        except Exception as e:
            st.error(f"Request failed: {e}")
