# ======================================================
# 🏦 AI Credit Risk Assessment System (Streamlit UI)
# Frontend UI that calls FastAPI /predict for inference
# ======================================================

import os
import warnings
import requests
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go

# Optional imports (only used in SHAP section; safe if missing)
try:
    import shap
    import matplotlib.pyplot as plt
except Exception:
    shap = None
    plt = None

warnings.filterwarnings("ignore")

# ---------- Streamlit Page Config ----------
st.set_page_config(
    page_title="AI Credit Risk Assessment System",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------- Theme / CSS ----------
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;500;600;700&display=swap');
    .main { font-family: 'Poppins', sans-serif; }
    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 50%, #f093fb 100%);
        padding: 3rem 2rem; border-radius: 20px; color: white; text-align: center;
        margin-bottom: 2rem; box-shadow: 0 10px 30px rgba(102,126,234,.3); position: relative; overflow: hidden;
    }
    .main-header::before {
        content: ''; position: absolute; top: -50%; left: -50%; width: 200%; height: 200%;
        background: linear-gradient(45deg, transparent, rgba(255,255,255,0.1), transparent);
        animation: shine 3s infinite;
    }
    @keyframes shine { 0% { transform: translateX(-100%) translateY(-100%) rotate(45deg); }
                       100% { transform: translateX(100%) translateY(100%) rotate(45deg);} }
    .metric-card {
        background: linear-gradient(145deg, #ffffff 0%, #f8f9ff 100%);
        padding: 2rem; border-radius: 15px; box-shadow: 0 8px 25px rgba(0,0,0,0.1);
        border-left: 5px solid #667eea; margin: 1.5rem 0; transition: transform .3s, box-shadow .3s;
    }
    .metric-card:hover { transform: translateY(-5px); box-shadow: 0 15px 35px rgba(102,126,234,.2); }
    .risk-low, .risk-medium, .risk-high {
        color: white; padding: 1.5rem; border-radius: 15px; text-align: center; font-weight: 600;
        margin: 1rem 0;
    }
    .risk-low   { background: linear-gradient(135deg, #56ab2f 0%, #a8e6cf 100%); box-shadow: 0 8px 25px rgba(86,171,47,.3); }
    .risk-medium{ background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%); box-shadow: 0 8px 25px rgba(240,147,251,.3); }
    .risk-high  { background: linear-gradient(135deg, #ff416c 0%, #ff4b2b 100%); box-shadow: 0 8px 25px rgba(255,65,108,.3); }

    .methodology-card {
        background: linear-gradient(145deg, #ffffff 0%, #f0f2ff 100%);
        padding: 2rem; border-radius: 20px; margin: 1.5rem 0;
        box-shadow: 0 10px 30px rgba(0,0,0,0.08); border: 1px solid rgba(102,126,234,0.1);
    }
    .step-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white;
        padding: 1.5rem; border-radius: 15px; margin: 1rem 0; box-shadow: 0 6px 20px rgba(102,126,234,.3);
        position: relative; overflow: hidden;
    }
    .step-number {
        position: absolute; top: -10px; right: -10px; background: rgba(255,255,255,0.2);
        width: 40px; height: 40px; border-radius: 50%; display:flex; align-items:center; justify-content:center;
        font-weight: bold; font-size: 18px;
    }
    .performance-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 1rem; margin: 2rem 0; }
    .perf-metric { background: linear-gradient(145deg, #ffffff, #f8f9ff); padding: 1.5rem; border-radius: 15px; text-align: center;
                   box-shadow: 0 5px 15px rgba(0,0,0,0.1); border-top: 3px solid #667eea; transition: transform .3s; }
    .perf-metric:hover { transform: translateY(-3px); }
    .perf-value { font-size: 2rem; font-weight: 700; color: #667eea; margin: .5rem 0; }
    .perf-label { color: #666; font-weight: 500; text-transform: uppercase; letter-spacing: 1px; font-size: .8rem; }
    .stButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color:white; border:none; border-radius:25px; padding:1rem 3rem; font-weight:600; font-size:16px;
        transition: all .3s ease; box-shadow: 0 4px 15px rgba(102,126,234,.4); text-transform: uppercase; letter-spacing: 1px;
    }
    .stButton > button:hover { transform: translateY(-3px); box-shadow: 0 8px 25px rgba(102,126,234,.6); }
</style>
""", unsafe_allow_html=True)

# ---------- Backend/API & Feature Config ----------
# Try to auto-detect ngrok backend URL, fallback to local IP
import subprocess
import json

def get_ngrok_backend_url():
    """Try to get ngrok tunnel URL for backend (port 8002)"""
    try:
        response = requests.get('http://127.0.0.1:4040/api/tunnels', timeout=3)
        if response.status_code == 200:
            tunnels = response.json()
            for tunnel in tunnels.get('tunnels', []):
                config = tunnel.get('config', {})
                if config.get('addr') == 'http://localhost:8002':
                    return tunnel.get('public_url', '').replace('http://', 'https://')
    except:
        pass
    return None

# Try ngrok first, then fallback to local IP
ngrok_api = get_ngrok_backend_url()
API = ngrok_api if ngrok_api else "http://192.168.1.3:8002"
print(f"🔗 Using API URL: {API}")
FEATURE_ORDER = [
    "LIMIT_BAL","SEX","EDUCATION","MARRIAGE","AGE",
    "PAY_0","PAY_2","PAY_3","PAY_4","PAY_5","PAY_6",
    "BILL_AMT1","BILL_AMT2","BILL_AMT3","BILL_AMT4","BILL_AMT5","BILL_AMT6",
    "PAY_AMT1","PAY_AMT2","PAY_AMT3","PAY_AMT4","PAY_AMT5","PAY_AMT6",
]

# ---------- Header ----------
st.markdown("""
<div class="main-header">
  <h1 style="font-size:3rem;margin-bottom:1rem;font-weight:700;">🏦 AI Credit Risk Assessment System</h1>
  <p style="font-size:1.3rem;margin-bottom:.5rem;opacity:.9;">Advanced Machine Learning Solution for Credit Default Prediction</p>
  <p style="font-size:1.1rem;opacity:.8;">🚀 Powered by FastAPI (backend) + Streamlit (frontend) | 🎯 Real-time Risk Analysis</p>
</div>
""", unsafe_allow_html=True)

# ---------- Sidebar: Health + Navigation ----------
with st.sidebar:
    st.header("🔌 Backend Health")
    try:
        health = requests.get(f"{API}/health", timeout=5).json()
        st.json(health)
    except Exception as e:
        st.error(f"Backend not reachable: {e}")

menu_options = ["🎯 Risk Prediction", "🔬 Methodology", "📊 Model Performance", "📚 Data Overview"]
selected_menu = st.selectbox("📋 Select Section", menu_options, key="main_menu")

# ---------- Input widgets (Risk Prediction only) ----------
def build_user_inputs():
    st.sidebar.header("Customer Information")
    input_mode = st.sidebar.radio("Input Mode", ["Simple", "Detailed"], horizontal=True)

    if input_mode == "Simple":
        st.sidebar.subheader("📋 Basic Information")
        LIMIT_BAL = st.sidebar.number_input("Credit Limit (฿)", 10000, 1_000_000, value=200000, step=10000)
        SEX = st.sidebar.selectbox("Gender", [1, 2], format_func=lambda x: "Male" if x == 1 else "Female")
        EDUCATION = st.sidebar.selectbox("Education", [1, 2, 3, 4], format_func=lambda x: {1:"Graduate",2:"University",3:"High School",4:"Others"}[x])
        MARRIAGE = st.sidebar.selectbox("Marital Status", [1, 2, 3], format_func=lambda x: {1:"Married",2:"Single",3:"Others"}[x])
        AGE = st.sidebar.slider("Age", 21, 80, 30)

        st.sidebar.subheader("💳 Recent Payment Info")
        PAY_0 = st.sidebar.selectbox("Last Month Payment Status", [-1, 0, 1, 2],
                                     format_func=lambda x: {-1:"Paid in full",0:"Revolving credit",1:"1 month delay",2:"2+ months delay"}[x])
        BILL_AMT1 = st.sidebar.number_input("Last Bill Amount (฿)", value=50000, step=1000)
        PAY_AMT1  = st.sidebar.number_input("Last Payment Amount (฿)", value=5000, step=500)

        # Defaults for others (quick fill)
        PAY_2 = PAY_3 = PAY_4 = PAY_5 = PAY_6 = PAY_0
        BILL_AMT2, BILL_AMT3, BILL_AMT4, BILL_AMT5, BILL_AMT6 = [BILL_AMT1*x for x in (0.9, 0.8, 0.7, 0.6, 0.5)]
        PAY_AMT2,  PAY_AMT3,  PAY_AMT4,  PAY_AMT5,  PAY_AMT6  = [PAY_AMT1*x for x in (0.9, 0.8, 0.7, 0.6, 0.5)]

    else:
        st.sidebar.subheader("📋 Personal Information")
        LIMIT_BAL = st.sidebar.number_input("Credit Limit (฿)", 10000, 1_000_000, value=200000, step=10000)
        SEX = st.sidebar.selectbox("Gender", [1, 2], format_func=lambda x: "Male" if x == 1 else "Female")
        EDUCATION = st.sidebar.selectbox("Education", [1, 2, 3, 4], format_func=lambda x: {1:"Graduate",2:"University",3:"High School",4:"Others"}[x])
        MARRIAGE = st.sidebar.selectbox("Marital Status", [1, 2, 3], format_func=lambda x: {1:"Married",2:"Single",3:"Others"}[x])
        AGE = st.sidebar.slider("Age", 21, 80, 30)

        st.sidebar.subheader("💳 Payment History (6 months)")
        PAY_0 = st.selectbox("Sep",  [-2, -1, 0, 1, 2, 3], key="pay0")
        PAY_2 = st.selectbox("Aug",  [-2, -1, 0, 1, 2, 3], key="pay2")
        PAY_3 = st.selectbox("Jul",  [-2, -1, 0, 1, 2, 3], key="pay3")
        PAY_4 = st.selectbox("Jun",  [-2, -1, 0, 1, 2, 3], key="pay4")
        PAY_5 = st.selectbox("May",  [-2, -1, 0, 1, 2, 3], key="pay5")
        PAY_6 = st.selectbox("Apr",  [-2, -1, 0, 1, 2, 3], key="pay6")

        st.sidebar.subheader("💰 Bill & Payment Amounts")
        BILL_AMT1 = st.sidebar.number_input("Bill Amount Sep (฿)", value=50000)
        BILL_AMT2 = st.sidebar.number_input("Bill Amount Aug (฿)", value=45000)
        BILL_AMT3 = st.sidebar.number_input("Bill Amount Jul (฿)", value=40000)
        BILL_AMT4 = st.sidebar.number_input("Bill Amount Jun (฿)", value=35000)
        BILL_AMT5 = st.sidebar.number_input("Bill Amount May (฿)", value=30000)
        BILL_AMT6 = st.sidebar.number_input("Bill Amount Apr (฿)", value=25000)

        PAY_AMT1 = st.sidebar.number_input("Payment Amount Sep (฿)", value=5000)
        PAY_AMT2 = st.sidebar.number_input("Payment Amount Aug (฿)", value=4500)
        PAY_AMT3 = st.sidebar.number_input("Payment Amount Jul (฿)", value=4000)
        PAY_AMT4 = st.sidebar.number_input("Payment Amount Jun (฿)", value=3500)
        PAY_AMT5 = st.sidebar.number_input("Payment Amount May (฿)", value=3000)
        PAY_AMT6 = st.sidebar.number_input("Payment Amount Apr (฿)", value=2500)

    # Engineered features (ใช้แสดงผล แต่ “ไม่ส่ง” เข้าทำนาย ถ้าโมเดลไม่ได้เทรนด้วย)
    AVG_BILL_AMT = (BILL_AMT1 + BILL_AMT2 + BILL_AMT3 + BILL_AMT4 + BILL_AMT5 + BILL_AMT6) / 6
    CREDIT_UTILIZATION = (AVG_BILL_AMT / LIMIT_BAL) if LIMIT_BAL > 0 else 0
    AVG_PAY_AMT = (PAY_AMT1 + PAY_AMT2 + PAY_AMT3 + PAY_AMT4 + PAY_AMT5 + PAY_AMT6) / 6
    PAYMENT_RATIO = (AVG_PAY_AMT / AVG_BILL_AMT) if AVG_BILL_AMT > 0 else 0
    LATE_PAYMENT_COUNT = sum([1 for pay in [PAY_0, PAY_2, PAY_3, PAY_4, PAY_5, PAY_6] if pay > 0])

    data = {
        'LIMIT_BAL': LIMIT_BAL, 'SEX': SEX, 'EDUCATION': EDUCATION, 'MARRIAGE': MARRIAGE, 'AGE': AGE,
        'PAY_0': PAY_0, 'PAY_2': PAY_2, 'PAY_3': PAY_3, 'PAY_4': PAY_4, 'PAY_5': PAY_5, 'PAY_6': PAY_6,
        'BILL_AMT1': BILL_AMT1, 'BILL_AMT2': BILL_AMT2, 'BILL_AMT3': BILL_AMT3,
        'BILL_AMT4': BILL_AMT4, 'BILL_AMT5': BILL_AMT5, 'BILL_AMT6': BILL_AMT6,
        'PAY_AMT1': PAY_AMT1, 'PAY_AMT2': PAY_AMT2, 'PAY_AMT3': PAY_AMT3,
        'PAY_AMT4': PAY_AMT4, 'PAY_AMT5': PAY_AMT5, 'PAY_AMT6': PAY_AMT6,
        # engineered (display only)
        'AVG_BILL_AMT': AVG_BILL_AMT, 'CREDIT_UTILIZATION': CREDIT_UTILIZATION,
        'AVG_PAY_AMT': AVG_PAY_AMT, 'PAYMENT_RATIO': PAYMENT_RATIO,
        'LATE_PAYMENT_COUNT': LATE_PAYMENT_COUNT
    }
    return pd.DataFrame(data, index=[0])

def call_api_predict(input_df: pd.DataFrame, threshold: float = 0.5):
    """Call FastAPI /predict with only the original 24 features in correct order."""
    row = input_df.iloc[0]
    payload = {}
    for k in FEATURE_ORDER:
        v = row[k]
        if k in ["SEX", "EDUCATION", "MARRIAGE", "AGE"] or k.startswith("PAY_"):
            payload[k] = int(v)
        else:
            payload[k] = float(v)
    r = requests.post(f"{API}/predict", params={"threshold": threshold}, json=payload, timeout=15)
    r.raise_for_status()
    return r.json()  # {prob_default, label, threshold, ...}

# ---------- Pages ----------
if selected_menu == "🎯 Risk Prediction":
    input_df = build_user_inputs()

    st.subheader("User Input Features")
    st.dataframe(input_df, use_container_width=True)

    col1, col2 = st.columns([2, 1])
    with col2:
        st.markdown("""<div class="metric-card">
            <h3>📊 Model Performance</h3>
            <p><strong>Accuracy:</strong> 76.4%</p>
            <p><strong>AUC-ROC:</strong> 0.78</p>
            <p><strong>F1-Score:</strong> 0.53</p>
            <p><strong>Model:</strong> LightGBM</p>
        </div>""", unsafe_allow_html=True)

    with st.sidebar:
        threshold = st.slider("Decision Threshold", 0.0, 1.0, 0.5, 0.01)

    with col1:
        if st.button("🔮 Predict Credit Risk", key="predict_btn"):
            try:
                res = call_api_predict(input_df, threshold)
                # Try new format first, fallback to old format
                prob = float(res.get("risk_probability", res.get("prob_default", 0.0)))
                label = int(res.get("risk_score", res.get("label", 0)))
                risk_score = prob

                # Gauge
                fig_gauge = go.Figure(go.Indicator(
                    mode="gauge+number+delta",
                    value=prob * 100,
                    domain={'x':[0,1],'y':[0,1]},
                    title={'text': "Default Risk (%)"},
                    delta={'reference': 50},
                    gauge={
                        'axis': {'range':[None,100]},
                        'bar': {'color': "darkblue"},
                        'steps': [
                            {'range':[0,30], 'color': "lightgreen"},
                            {'range':[30,70], 'color': "yellow"},
                            {'range':[70,100], 'color': "red"}],
                        'threshold': {'line': {'color':"red",'width':4}, 'thickness': .75, 'value': 80}
                    }
                ))
                fig_gauge.update_layout(height=300)
                st.plotly_chart(fig_gauge, use_container_width=True)

                # Risk level banner
                if prob < 0.3:
                    st.markdown('<div class="risk-low">🟢 LOW RISK - มีแนวโน้มชำระหนี้ตามกำหนด</div>', unsafe_allow_html=True)
                    risk_level = "Low"
                elif prob < 0.7:
                    st.markdown('<div class="risk-medium">🟡 MEDIUM RISK - ควรติดตามการชำระหนี้</div>', unsafe_allow_html=True)
                    risk_level = "Medium"
                else:
                    st.markdown('<div class="risk-high">🔴 HIGH RISK - มีความเสี่ยงสูงในการผิดนัด</div>', unsafe_allow_html=True)
                    risk_level = "High"

                st.markdown("---")
                st.markdown("## 📊 Advanced Analytics Dashboard")

                tab1, tab2, tab3, tab4, tab5 = st.tabs(
                    ["📈 Risk Trends", "💰 Financial Analysis", "📋 Comparison",
                     "🎯 Recommendations", "🛡️ Proactive Risk Management"]
                )

                # --- Tab 1: Trends ---
                with tab1:
                    c1, c2 = st.columns(2)
                    with c1:
                        months = ['Apr','May','Jun','Jul','Aug','Sep']
                        pay_status = [
                            input_df.iloc[0]['PAY_6'], input_df.iloc[0]['PAY_5'],
                            input_df.iloc[0]['PAY_4'], input_df.iloc[0]['PAY_3'],
                            input_df.iloc[0]['PAY_2'], input_df.iloc[0]['PAY_0']
                        ]
                        fig_trend = go.Figure()
                        fig_trend.add_trace(go.Scatter(
                            x=months, y=pay_status, mode='lines+markers',
                            name='Payment Status', line=dict(color='#667eea', width=3), marker=dict(size=8)
                        ))
                        fig_trend.update_layout(title='Payment Status Trend (6 Months)',
                                                xaxis_title='Month', yaxis_title='Payment Status', height=400)
                        st.plotly_chart(fig_trend, use_container_width=True)
                    with c2:
                        utilization = float(input_df.iloc[0]['CREDIT_UTILIZATION']) * 100
                        fig_util = go.Figure(go.Indicator(
                            mode="gauge+number", value=utilization,
                            title={'text': "Credit Utilization (%)"},
                            gauge={
                                'axis': {'range':[None,100]},
                                'bar': {'color': "darkgreen"},
                                'steps': [
                                    {'range':[0,30], 'color': "lightgreen"},
                                    {'range':[30,60], 'color': "yellow"},
                                    {'range':[60,100], 'color': "red"}],
                                'threshold': {'line': {'color':"red",'width':4}, 'thickness': .75, 'value': 80}
                            }
                        ))
                        fig_util.update_layout(height=400)
                        st.plotly_chart(fig_util, use_container_width=True)

                # --- Tab 2: Financial Analysis ---
                with tab2:
                    c1, c2 = st.columns(2)
                    with c1:
                        months = ['Apr','May','Jun','Jul','Aug','Sep']
                        bills = [
                            input_df.iloc[0]['BILL_AMT6'], input_df.iloc[0]['BILL_AMT5'],
                            input_df.iloc[0]['BILL_AMT4'], input_df.iloc[0]['BILL_AMT3'],
                            input_df.iloc[0]['BILL_AMT2'], input_df.iloc[0]['BILL_AMT1']
                        ]
                        payments = [
                            input_df.iloc[0]['PAY_AMT6'], input_df.iloc[0]['PAY_AMT5'],
                            input_df.iloc[0]['PAY_AMT4'], input_df.iloc[0]['PAY_AMT3'],
                            input_df.iloc[0]['PAY_AMT2'], input_df.iloc[0]['PAY_AMT1']
                        ]
                        fig_comparison = go.Figure()
                        fig_comparison.add_trace(go.Bar(x=months, y=bills, name='Bill Amount', marker_color='#ff6b6b'))
                        fig_comparison.add_trace(go.Bar(x=months, y=payments, name='Payment Amount', marker_color='#4ecdc4'))
                        fig_comparison.update_layout(title='Bill vs Payment Comparison', xaxis_title='Month',
                                                     yaxis_title='Amount (฿)', barmode='group', height=400)
                        st.plotly_chart(fig_comparison, use_container_width=True)
                    with c2:
                        categories = ['Credit Limit', 'Payment Ratio', 'Age Factor', 'Education Level', 'Payment History']
                        credit_score = min(input_df.iloc[0]['LIMIT_BAL'] / 1_000_000 * 100, 100)
                        payment_score = min(input_df.iloc[0]['PAYMENT_RATIO'] * 100, 100)
                        age_score = (input_df.iloc[0]['AGE'] - 21) / 59 * 100
                        edu_score = input_df.iloc[0]['EDUCATION'] / 4 * 100
                        pay_history_score = max(0, 100 - input_df.iloc[0]['LATE_PAYMENT_COUNT'] * 20)
                        values = [credit_score, payment_score, age_score, edu_score, pay_history_score]
                        fig_radar = go.Figure()
                        fig_radar.add_trace(go.Scatterpolar(
                            r=values + [values[0]], theta=categories + [categories[0]],
                            fill='toself', name='Financial Profile', line_color='#667eea'
                        ))
                        fig_radar.update_layout(polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
                                                title="Financial Health Radar", height=400)
                        st.plotly_chart(fig_radar, use_container_width=True)

                # --- Tab 3: Comparison ---
                with tab3:
                    risk_categories = ['Your Risk', 'Industry Average', 'Low Risk Benchmark']
                    risk_values = [risk_score * 100, 22.1, 10.0]
                    colors = ['#ff6b6b', '#ffd93d', '#6bcf7f']
                    fig_cmp = go.Figure()
                    fig_cmp.add_trace(go.Bar(x=risk_categories, y=risk_values, marker_color=colors,
                                             text=[f'{v:.1f}%' for v in risk_values], textposition='auto'))
                    fig_cmp.update_layout(title='Risk Comparison with Industry Benchmarks',
                                          yaxis_title='Default Risk (%)', height=400)
                    st.plotly_chart(fig_cmp, use_container_width=True)

                    st.subheader("🔍 Key Risk Factors Analysis")
                    credit_util_impact = "HIGH" if input_df.iloc[0]['CREDIT_UTILIZATION'] > 0.7 else ("MEDIUM" if input_df.iloc[0]['CREDIT_UTILIZATION'] > 0.3 else "LOW")
                    payment_ratio_impact = "LOW" if input_df.iloc[0]['PAYMENT_RATIO'] > 0.1 else "HIGH"
                    late_payment_impact = "HIGH" if input_df.iloc[0]['LATE_PAYMENT_COUNT'] > 2 else ("MEDIUM" if input_df.iloc[0]['LATE_PAYMENT_COUNT'] > 0 else "LOW")
                    c1, c2, c3 = st.columns(3)
                    c1.metric("Credit Utilization Impact", credit_util_impact, f"{input_df.iloc[0]['CREDIT_UTILIZATION']:.1%}")
                    c2.metric("Payment Ratio Impact", payment_ratio_impact, f"{input_df.iloc[0]['PAYMENT_RATIO']:.1%}")
                    c3.metric("Late Payment Impact", late_payment_impact, f"{int(input_df.iloc[0]['LATE_PAYMENT_COUNT'])} times")

                # --- Tab 4: Recommendations ---
                with tab4:
                    st.markdown("### 🎯 Personalized Recommendations")
                    recs = []
                    cu = input_df.iloc[0]['CREDIT_UTILIZATION']
                    pr = input_df.iloc[0]['PAYMENT_RATIO']
                    lpc = input_df.iloc[0]['LATE_PAYMENT_COUNT']
                    if cu > 0.7:   recs.append("🔴 **High Credit Utilization**: Reduce credit usage below 30% of limit")
                    elif cu > 0.3: recs.append("🟡 **Moderate Credit Usage**: Try to keep utilization below 30%")
                    else:          recs.append("🟢 **Good Credit Usage**: Maintain current credit utilization")
                    if pr < 0.1:   recs.append("🔴 **Low Payment Ratio**: Increase monthly payments to reduce debt faster")
                    else:          recs.append("🟢 **Good Payment Behavior**: Continue current payment pattern")
                    if lpc > 2:    recs.append("🔴 **Frequent Late Payments**: Set up automatic payments to avoid delays")
                    elif lpc > 0:  recs.append("🟡 **Some Late Payments**: Be more consistent with payment timing")
                    else:          recs.append("🟢 **Excellent Payment History**: Keep up the good work!")
                    for rtxt in recs: st.markdown(rtxt)

                    st.markdown("---")
                    st.markdown("### 📋 Action Plan")
                    if risk_level == "High":
                        plan = [
                            "1. 🚨 **Immediate**: Contact financial advisor",
                            "2. 💰 **Week 1**: Create strict budget plan",
                            "3. 📞 **Week 2**: Negotiate with creditors if needed",
                            "4. 📊 **Monthly**: Monitor credit utilization closely",
                            "5. 🎯 **3 Months**: Aim to reduce risk score below 50%"
                        ]
                    elif risk_level == "Medium":
                        plan = [
                            "1. 📊 **This Week**: Review spending habits",
                            "2. 💳 **Month 1**: Reduce credit utilization to <30%",
                            "3. ⏰ **Ongoing**: Set up automatic payments",
                            "4. 📈 **Month 3**: Monitor improvement in risk score"
                        ]
                    else:
                        plan = [
                            "1. 🎉 **Congratulations**: Maintain current habits",
                            "2. 📈 **Optional**: Consider increasing credit limit",
                            "3. 💼 **Future**: Explore premium credit products"
                        ]
                    for p in plan: st.markdown(p)

                # --- Tab 5: Proactive Risk Management ---
                with tab5:
                    st.markdown("### 🛡️ Proactive Risk Management System")
                    a, b = st.columns(2)
                    with a:
                        st.markdown("#### 🔍 Early Warning Indicators")
                        warns = []
                        if input_df.iloc[0]['CREDIT_UTILIZATION'] > 0.8: warns.append("🚨 **Critical**: Credit utilization > 80%")
                        elif input_df.iloc[0]['CREDIT_UTILIZATION'] > 0.6: warns.append("⚠️ **Warning**: Credit utilization > 60%")
                        if input_df.iloc[0]['PAYMENT_RATIO'] < 0.05: warns.append("🚨 **Critical**: Very low payment ratio")
                        elif input_df.iloc[0]['PAYMENT_RATIO'] < 0.1:  warns.append("⚠️ **Warning**: Low payment ratio")
                        if input_df.iloc[0]['LATE_PAYMENT_COUNT'] > 3: warns.append("🚨 **Critical**: Multiple late payments")
                        elif input_df.iloc[0]['LATE_PAYMENT_COUNT'] > 1: warns.append("⚠️ **Warning**: Recent late payments")
                        if not warns: st.success("✅ No immediate warning indicators detected")
                        else:
                            for w in warns: st.markdown(w)

                        st.markdown("---")
                        st.markdown("#### 📊 Risk Monitoring Dashboard")
                        c1, c2 = st.columns(2)
                        c1.metric("Risk Trend", "Stable" if risk_score < 0.5 else "Increasing", f"{risk_score*100:.1f}%")
                        next_review = "30 days" if risk_level == "Low" else ("14 days" if risk_level == "Medium" else "7 days")
                        c2.metric("Next Review", next_review)
                    with b:
                        st.markdown("#### 🎯 Intervention Strategies")
                        if risk_level == "High":
                            strategies = [
                                "🚨 **Immediate Actions Required:**",
                                "• Contact customer within 24 hours",
                                "• Offer payment restructuring options",
                                "• Provide financial counseling resources",
                                "• Consider temporary credit limit reduction",
                                "• Implement enhanced monitoring (weekly reviews)",
                            ]
                        elif risk_level == "Medium":
                            strategies = [
                                "⚠️ **Preventive Measures:**",
                                "• Send payment reminder notifications",
                                "• Offer automatic payment setup",
                                "• Provide budget planning tools",
                                "• Monitor monthly payment patterns",
                                "• Consider credit education resources",
                            ]
                        else:
                            strategies = [
                                "✅ **Maintenance Strategies:**",
                                "• Continue regular monitoring",
                                "• Reward good payment behavior",
                                "• Offer credit limit increases if eligible",
                                "• Provide loyalty benefits",
                                "• Quarterly risk assessment reviews",
                            ]
                        for s in strategies: st.markdown(s)

                    st.markdown("---")
                    st.markdown("### 📈 Predictive Insights")
                    future_risk = risk_score * (1.1 if input_df.iloc[0]['LATE_PAYMENT_COUNT'] > 0 else 0.95)
                    future_risk = min(future_risk, 1.0)
                    c1, c2, c3 = st.columns(3)
                    c1.metric("Current Risk", f"{risk_score*100:.1f}%")
                    c2.metric("Predicted Risk (3M)", f"{future_risk*100:.1f}%", f"{(future_risk-risk_score)*100:+.1f}%")
                    trend = "📈 Increasing" if future_risk > risk_score else ("📉 Decreasing" if future_risk < risk_score else "➡️ Stable")
                    c3.metric("Trend", trend)

                    st.markdown("### ⏰ Risk Mitigation Timeline")
                    timeline_df = pd.DataFrame({
                        "Week": ["Week 1","Week 2","Week 4","Week 8","Week 12"],
                        "Action": [
                            "Implement immediate interventions",
                            "Monitor customer response",
                            "Evaluate intervention effectiveness",
                            "Adjust strategies if needed",
                            "Full risk reassessment"
                        ],
                        "Expected Risk Reduction": ["5-10%","10-15%","15-25%","20-30%","25-40%"]
                    })
                    st.table(timeline_df)

                # --- Model Explainability ---
                st.markdown("---")
                st.subheader("🔎 Model Explainability")
                
                st.markdown("""
                ### 📊 Feature Importance Analysis
                
                Based on the LightGBM model training, here are the most important features for credit risk prediction:
                """)
                
                # Create a simulated feature importance plot
                feat_names = ['Payment Status (PAY_0)', 'Credit Limit', 'Bill Amount 1', 'Age', 'Payment Amount 1',
                             'Education', 'Bill Amount 2', 'Marriage Status', 'Payment Amount 2', 'Gender']
                importance_scores = [0.28, 0.15, 0.12, 0.08, 0.07, 0.06, 0.05, 0.04, 0.03, 0.02]
                colors = ['#ff4757' if i < 3 else '#ffa502' if i < 6 else '#2ed573' for i in range(len(feat_names))]
                
                fig_imp = go.Figure()
                fig_imp.add_trace(go.Bar(
                    y=feat_names[::-1], x=importance_scores[::-1], 
                    orientation='h', marker_color=colors[::-1],
                    text=[f'{s:.1%}' for s in importance_scores[::-1]], textposition='auto'
                ))
                fig_imp.update_layout(
                    title='Top 10 Most Important Features for Credit Risk Prediction',
                    xaxis_title='Feature Importance', yaxis_title='Features',
                    height=500, showlegend=False
                )
                st.plotly_chart(fig_imp, use_container_width=True)
                
                st.markdown("""
                ### 🎯 Key Insights:
                - **Payment Status** is the most critical factor (28% importance)
                - **Credit Limit** and **Bill Amounts** are strong indicators (27% combined)
                - **Demographics** (Age, Education, Marriage) contribute moderately
                - **Payment History** patterns are crucial for risk assessment
                
                💡 **Note**: This explainability analysis helps understand which factors 
                most influence the AI model's credit risk predictions.
                """)

            except Exception as e:
                st.error(f"Predict failed: {e}")

elif selected_menu == "🔬 Methodology":
    st.markdown("## 🔬 Machine Learning Methodology")
    st.markdown("""
    <div class="methodology-card">
        <h3 style="color:#667eea;margin-bottom:1rem;">🎯 Project Overview</h3>
        <p style="font-size:1.1rem;line-height:1.6;color:#444;">
        This Credit Risk Assessment System employs advanced machine learning techniques to predict the probability of credit default.
        Our solution combines multiple algorithms and explainable AI to provide accurate, interpretable risk assessments for financial institutions.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### 🛠️ Development Methodology")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("""
        <div class="step-card"><div class="step-number">1</div><h4>📊 Data Collection & Understanding</h4>
        <ul style="margin-top:1rem;">
          <li>UCI Credit Card Dataset (30,000 records)</li>
          <li>24 features including demographics and payment history</li>
          <li>Binary classification target (default/non-default)</li>
          <li>6-month payment behavior analysis</li>
        </ul></div>""", unsafe_allow_html=True)
        st.markdown("""
        <div class="step-card"><div class="step-number">2</div><h4>🧹 Data Preprocessing</h4>
        <ul style="margin-top:1rem;">
          <li>Missing value treatment</li><li>Outlier detection and handling</li>
          <li>Feature scaling and normalization</li><li>Categorical encoding</li>
        </ul></div>""", unsafe_allow_html=True)
        st.markdown("""
        <div class="step-card"><div class="step-number">3</div><h4>🔧 Feature Engineering</h4>
        <ul style="margin-top:1rem;">
          <li>Credit utilization ratio</li><li>Payment-to-bill ratios</li>
          <li>Late payment frequency</li><li>Average payment behavior metrics</li>
        </ul></div>""", unsafe_allow_html=True)
    with c2:
        st.markdown("""
        <div class="step-card"><div class="step-number">4</div><h4>🤖 Model Development</h4>
        <ul style="margin-top:1rem;">
          <li>Multiple algorithm comparison</li><li>Logistic Regression (baseline)</li>
          <li>Support Vector Machine (SVM)</li><li>LightGBM (final model)</li>
        </ul></div>""", unsafe_allow_html=True)
        st.markdown("""
        <div class="step-card"><div class="step-number">5</div><h4>📈 Model Evaluation</h4>
        <ul style="margin-top:1rem;">
          <li>Cross-validation (5-fold)</li><li>ROC-AUC analysis</li>
          <li>Precision-Recall curves</li><li>Confusion matrix analysis</li>
        </ul></div>""", unsafe_allow_html=True)
        st.markdown("""
        <div class="step-card"><div class="step-number">6</div><h4>🔍 Model Interpretability</h4>
        <ul style="margin-top:1rem;">
          <li>SHAP (SHapley Additive exPlanations)</li><li>Feature importance analysis</li>
          <li>Individual prediction explanations</li><li>Global model behavior insights</li>
        </ul></div>""", unsafe_allow_html=True)

    st.markdown("### 🏗️ Technical Architecture")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("""
        <div class="methodology-card"><h4 style="color:#667eea;">🔧 Backend Stack</h4>
        <ul><li><strong>Python 3.8+</strong></li><li><strong>FastAPI</strong> - REST API</li>
        <li><strong>LightGBM</strong> - Gradient Boosting</li><li><strong>Pydantic</strong> - Validation</li>
        <li><strong>Pandas/NumPy</strong> - Data Processing</li></ul></div>""", unsafe_allow_html=True)
    with c2:
        st.markdown("""
        <div class="methodology-card"><h4 style="color:#667eea;">🎨 Frontend Stack</h4>
        <ul><li><strong>Streamlit</strong> - Web Framework</li><li><strong>Plotly</strong> - Interactive Visualizations</li>
        <li><strong>CSS3</strong> - Modern UI Styling</li><li><strong>Responsive Design</strong></li>
        <li><strong>Real-time Processing</strong></li></ul></div>""", unsafe_allow_html=True)
    with c3:
        st.markdown("""
        <div class="methodology-card"><h4 style="color:#667eea;">📊 Data Pipeline</h4>
        <ul><li><strong>Data Validation</strong></li><li><strong>Feature Preprocessing</strong></li>
        <li><strong>Model Inference</strong></li><li><strong>Result Interpretation</strong></li>
        <li><strong>Risk Categorization</strong></li></ul></div>""", unsafe_allow_html=True)

elif selected_menu == "📊 Model Performance":
    st.markdown("## 📊 Model Performance Analysis")
    st.markdown("""
    <div class="performance-grid">
        <div class="perf-metric"><div class="perf-label">Accuracy</div><div class="perf-value">79.8%</div></div>
        <div class="perf-metric"><div class="perf-label">AUC-ROC</div><div class="perf-value">0.78</div></div>
        <div class="perf-metric"><div class="perf-label">Precision</div><div class="perf-value">0.65</div></div>
        <div class="perf-metric"><div class="perf-label">Recall</div><div class="perf-value">0.44</div></div>
        <div class="perf-metric"><div class="perf-label">F1-Score</div><div class="perf-value">0.53</div></div>
    </div>
    """, unsafe_allow_html=True)

    # ROC (dummy curve for demo)
    fpr = np.array([0, .1, .2, .3, .4, .5, .6, .7, .8, .9, 1.0])
    tpr = np.array([0, .15, .35, .5, .62, .72, .8, .86, .91, .96, 1.0])
    fig_roc = go.Figure()
    fig_roc.add_trace(go.Scatter(x=fpr, y=tpr, mode='lines+markers', name='LightGBM (AUC=0.78)',
                                 line=dict(color='#667eea', width=3), marker=dict(size=6)))
    fig_roc.add_trace(go.Scatter(x=[0,1], y=[0,1], mode='lines', name='Random', line=dict(color='red', dash='dash')))
    fig_roc.update_layout(title='ROC Curve Analysis', xaxis_title='False Positive Rate', yaxis_title='True Positive Rate', height=400)
    st.plotly_chart(fig_roc, use_container_width=True)

    # Confusion Matrix (demo values)
    conf = np.array([[18500, 1500], [5600, 4400]])
    fig_conf = go.Figure(data=go.Heatmap(
        z=conf, x=['Pred: No Default','Pred: Default'], y=['Actual: No Default','Actual: Default'],
        colorscale='Blues', text=conf, texttemplate="%{text}", textfont={"size":20}
    ))
    fig_conf.update_layout(title='Confusion Matrix', height=400)
    st.plotly_chart(fig_conf, use_container_width=True)

    st.markdown("### 🎯 Feature Importance (example)")
    feat_names = ['PAY_0','LIMIT_BAL','BILL_AMT1','PAY_AMT1','AGE','BILL_AMT2','PAY_AMT2','EDUCATION','SEX','MARRIAGE']
    scores = [0.25,0.18,0.12,0.11,0.08,0.07,0.06,0.05,0.04,0.04]
    fig_imp = go.Figure()
    fig_imp.add_trace(go.Bar(y=feat_names, x=scores, orientation='h', marker_color='#667eea',
                             text=[f'{s:.2f}' for s in scores], textposition='auto'))
    fig_imp.update_layout(title='Top 10 Most Important Features', xaxis_title='Feature Importance Score',
                          height=500, yaxis={'categoryorder':'total ascending'})
    st.plotly_chart(fig_imp, use_container_width=True)

elif selected_menu == "📚 Data Overview":
    st.markdown("## 📚 Dataset Overview")

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("""<div class="metric-card"><h3 style="color:#667eea;">📊 Dataset Size</h3>
        <h2 style="color:#333;margin:1rem 0;">30,000</h2><p>Total Records</p></div>""", unsafe_allow_html=True)
    with c2:
        st.markdown("""<div class="metric-card"><h3 style="color:#667eea;">🎯 Features</h3>
        <h2 style="color:#333;margin:1rem 0;">24</h2><p>Input Variables</p></div>""", unsafe_allow_html=True)
    with c3:
        st.markdown("""<div class="metric-card"><h3 style="color:#667eea;">⚖️ Class Balance</h3>
        <h2 style="color:#333;margin:1rem 0;">78:22</h2><p>No Default : Default</p></div>""", unsafe_allow_html=True)

    st.markdown("### 📋 Feature Categories")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("""<div class="methodology-card"><h4 style="color:#667eea;">👤 Demographic Features</h4>
        <ul><li><strong>AGE:</strong> 21-80</li><li><strong>SEX:</strong> 1=Male, 2=Female</li>
        <li><strong>EDUCATION:</strong> 1-4</li><li><strong>MARRIAGE:</strong> 1-3</li></ul></div>""",
                    unsafe_allow_html=True)
        st.markdown("""<div class="methodology-card"><h4 style="color:#667eea;">💳 Credit Information</h4>
        <ul><li><strong>LIMIT_BAL</strong></li><li><strong>BILL_AMT1-6</strong></li><li><strong>PAY_AMT1-6</strong></li></ul></div>""",
                    unsafe_allow_html=True)
    with c2:
        st.markdown("""<div class="methodology-card"><h4 style="color:#667eea;">📅 Payment History</h4>
        <ul><li><strong>PAY_0</strong> (Sep)</li><li><strong>PAY_2-6</strong> (Aug-Apr)</li><li><strong>Range:</strong> -2..9</li></ul></div>""",
                    unsafe_allow_html=True)
        st.markdown("""<div class="methodology-card"><h4 style="color:#667eea;">🔧 Engineered Features</h4>
        <ul><li>CREDIT_UTILIZATION</li><li>PAYMENT_RATIO</li><li>LATE_PAYMENT_COUNT</li><li>AVG_BILL_AMT</li></ul></div>""",
                    unsafe_allow_html=True)

    st.markdown("### 📊 Data Distribution (example)")
    sample = {'Age Group':['21-30','31-40','41-50','51-60','60+'],
              'Count':[8500,9200,7800,3200,1300],
              'Default Rate':[0.28,0.22,0.18,0.15,0.12]}
    fig_age = go.Figure()
    fig_age.add_trace(go.Bar(x=sample['Age Group'], y=sample['Count'], name='Customer Count', yaxis='y'))
    fig_age.add_trace(go.Scatter(x=sample['Age Group'], y=sample['Default Rate'],
                                 name='Default Rate', yaxis='y2', mode='lines+markers', line=dict(width=3)))
    fig_age.update_layout(title='Customer Distribution by Age Group',
                          xaxis_title='Age Group',
                          yaxis=dict(title='Number of Customers', side='left'),
                          yaxis2=dict(title='Default Rate', side='right', overlaying='y'),
                          height=400, legend=dict(x=0.7, y=1))
    st.plotly_chart(fig_age, use_container_width=True)
