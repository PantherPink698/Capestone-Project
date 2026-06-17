import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_auc_score, average_precision_score, confusion_matrix
from imblearn.over_sampling import SMOTE

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Bank Fraud Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────────
# CUSTOM CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
    .stApp { background-color: #0B1220; }
    section[data-testid="stSidebar"] { background-color: #0d1b2a; }
    h1, h2, h3 { color: white !important; }
    div[data-testid="metric-container"] {
        background: #1a2744;
        border: 1px solid #2563eb33;
        border-radius: 10px;
        padding: 15px;
    }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# HELPER FUNCTIONS
# ─────────────────────────────────────────────
def amount_risk_band(amount):
    if amount < 2:   return 0
    elif amount < 50:  return 1
    elif amount < 200: return 2
    else:              return 3

def build_features(df, amount_mean, amount_std, window_size=5000):
    df = df.copy()
    
    # If raw Amount exists → compute features
    if 'Amount' in df.columns or 'amount' in df.columns:
        col = 'Amount' if 'Amount' in df.columns else 'amount'
        df['log_amount']       = np.log1p(df[col])
        df['amount_risk_band'] = df[col].apply(amount_risk_band)
        df['amount_deviation'] = (df[col] - amount_mean) / amount_std
    # Else: assume features already exist (your case)
    
    # Class column (you have 'actual_fraud')
    class_col = 'actual_fraud' if 'actual_fraud' in df.columns else 'Class' if 'Class' in df.columns else 'class'
    
    df['rolling_fraud_rate'] = (
        df[class_col].shift(1)
        .rolling(window=window_size, min_periods=1)
        .mean()
        .fillna(0)
    )
    return df

FEATURE_COLS = ['V' + str(i) for i in range(1, 29)] + [
    'log_amount', 'amount_risk_band', 'amount_deviation', 'rolling_fraud_rate'
]

# ─────────────────────────────────────────────
# LOAD & TRAIN
# ─────────────────────────────────────────────
@st.cache_resource(show_spinner=True)
def load_and_train(csv_path):
    df = pd.read_csv(csv_path)
    df = df.rename(columns=str.strip)
    
    # Drop unnecessary columns if present
    df = df.drop(columns=['Time', 'time'], errors='ignore')
    df = df.reset_index(drop=True)

    split_index = int(len(df) * 0.8)
    train_df = df.iloc[:split_index].copy()
    test_df  = df.iloc[split_index:].copy()

    # Amount handling (your data may not have it)
    if 'Amount' in df.columns or 'amount' in df.columns:
        amount_col = 'Amount' if 'Amount' in df.columns else 'amount'
        amount_mean = train_df[amount_col].mean()
        amount_std  = train_df[amount_col].std()
    else:
        amount_mean = 88.0
        amount_std  = 250.0

    # Build / ensure features
    train_df = build_features(train_df, amount_mean, amount_std)

    # Rolling fraud rate for test set (no leakage)
    class_col = 'actual_fraud' if 'actual_fraud' in df.columns else 'Class' if 'Class' in df.columns else 'class'
    
    combined = pd.concat([train_df[[class_col]], test_df[[class_col]]]).reset_index(drop=True)
    combined['rolling_fraud_rate'] = (
        combined[class_col].shift(1)
        .rolling(window=5000, min_periods=1)
        .mean()
        .fillna(0)
    )

    test_df = build_features(test_df, amount_mean, amount_std)
    test_df['rolling_fraud_rate'] = combined.iloc[split_index:]['rolling_fraud_rate'].values

    # Feature columns
    X_train = train_df[FEATURE_COLS]
    y_train = train_df[class_col]
    X_test  = test_df[FEATURE_COLS]
    y_test  = test_df[class_col]

    # SMOTE + Model
    sm = SMOTE(random_state=42, k_neighbors=3)
    X_res, y_res = sm.fit_resample(X_train, y_train)

    model = Pipeline([
        ('scaler', StandardScaler()),
        ('rf', RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            min_samples_leaf=5,
            class_weight='balanced_subsample',
            random_state=42,
            n_jobs=-1
        ))
    ])
    model.fit(X_res, y_res)

    y_proba = model.predict_proba(X_test)[:, 1]

    block_cutoff  = np.percentile(y_proba, 99.5)
    review_cutoff = np.percentile(y_proba, 98.0)

    def assign(p):
        if p >= block_cutoff:  return "Block"
        if p >= review_cutoff: return "Review"
        return "Approve"

    decision_df = pd.DataFrame({
        'actual_fraud': y_test.values,
        'risk_score':   y_proba,
        'decision':     [assign(p) for p in y_proba]
    })

    roc   = roc_auc_score(y_test, y_proba)
    prauc = average_precision_score(y_test, y_proba)

    return model, decision_df, roc, prauc, amount_mean, amount_std, df
# ─────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/bank.png", width=64)
    st.title("🛡️ Fraud Detector")
    st.markdown("---")
    uploaded = st.file_uploader("Upload data.csv", type=["csv"])
    st.markdown("---")
    fn_cost = st.slider("Missed Fraud Cost ($)", 100, 1000, 500, 50)
    fp_cost = st.slider("False Block Cost ($)",  1,   50,   10,  1)
    st.markdown("---")
    st.caption("Capstone Project • Bank Fraud Detection")

# ─────────────────────────────────────────────
# FIND CSV
# ─────────────────────────────────────────────
st.title("🛡️ Bank Fraud Detection System")
st.markdown("*Real-time transaction risk scoring using Random Forest + SMOTE*")
st.markdown("---")

if uploaded:
    import tempfile, shutil
    with tempfile.NamedTemporaryFile(delete=False, suffix=".csv") as tmp:
        shutil.copyfileobj(uploaded, tmp)
        csv_path = tmp.name
elif os.path.exists("data.csv"):
    csv_path = "data.csv"
elif os.path.exists("data/data.csv"):
    csv_path = "data/data.csv"
elif os.path.exists("data.csv"):
    csv_path = "data.csv"
else:
    st.warning("⬆️ Please upload your **data.csv** file using the sidebar.")
    st.info("Expected columns: V1–V28, Amount, Class")
    st.stop()

with st.spinner("🔄 Training model with SMOTE balancing... (first load only, ~1 min)"):
    model, decision_df, roc_auc, pr_auc, amount_mean, amount_std, raw_df = load_and_train(csv_path)

# ─────────────────────────────────────────────
# KPI VALUES
# ─────────────────────────────────────────────
total_txns     = len(decision_df)
total_fraud    = int(decision_df['actual_fraud'].sum())
fraud_detected = int(decision_df[(decision_df['actual_fraud']==1) & (decision_df['decision'].isin(['Block','Review']))].shape[0])
fraud_missed   = int(decision_df[(decision_df['actual_fraud']==1) & (decision_df['decision']=='Approve')].shape[0])
baseline_cost  = total_fraud * fn_cost
system_cost    = (
    fraud_missed * fn_cost +
    decision_df[(decision_df.actual_fraud==0) & (decision_df.decision=='Block')].shape[0]  * fp_cost +
    decision_df[(decision_df.actual_fraud==0) & (decision_df.decision=='Review')].shape[0] * 2
)
net_savings    = baseline_cost - system_cost
detection_rate = (fraud_detected / total_fraud * 100) if total_fraud > 0 else 0

# ─────────────────────────────────────────────
# TABS
# ─────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Overview", "🔍 Model Performance", "💰 Cost Analysis", "📋 Transactions", "🔮 Predict"
])

# ══════════════════════════════════
# TAB 1 — OVERVIEW
# ══════════════════════════════════
with tab1:
    st.subheader("System KPIs")
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total Transactions", f"{total_txns:,}")
    c2.metric("Total Fraud Cases",  f"{total_fraud:,}")
    c3.metric("Fraud Detected",     f"{fraud_detected:,}", f"{detection_rate:.1f}% catch rate")
    c4.metric("Fraud Missed",       f"{fraud_missed:,}")
    c5.metric("Net Savings",        f"${net_savings:,.0f}", "vs no system")

    st.markdown("---")
    col1, col2 = st.columns(2)

    with col1:
        cc = decision_df['actual_fraud'].value_counts().reset_index()
        cc.columns = ['Class', 'Count']
        cc['Class'] = cc['Class'].map({0: 'Genuine', 1: 'Fraud'})
        fig = px.pie(cc, names='Class', values='Count',
                     title='Transaction Class Distribution',
                     color='Class',
                     color_discrete_map={'Genuine': '#3b82f6', 'Fraud': '#ef4444'},
                     hole=0.5)
        fig.update_layout(paper_bgcolor='#0B1220', plot_bgcolor='#0B1220', font_color='white')
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        dd = decision_df['decision'].value_counts().reset_index()
        dd.columns = ['Decision', 'Count']
        fig = px.bar(dd, x='Decision', y='Count', title='Decision Distribution',
                     color='Decision',
                     color_discrete_map={'Block': '#ef4444', 'Review': '#f59e0b', 'Approve': '#22c55e'})
        fig.update_layout(paper_bgcolor='#0B1220', plot_bgcolor='#1a2744',
                          font_color='white', showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    fig = px.histogram(decision_df, x='risk_score', nbins=80,
                       color='actual_fraud',
                       color_discrete_map={0: '#3b82f6', 1: '#ef4444'},
                       title='Risk Score Distribution (Blue=Genuine, Red=Fraud)',
                       barmode='overlay', opacity=0.7)
    fig.update_layout(paper_bgcolor='#0B1220', plot_bgcolor='#1a2744', font_color='white')
    st.plotly_chart(fig, use_container_width=True)

# ══════════════════════════════════
# TAB 2 — MODEL PERFORMANCE
# ══════════════════════════════════
with tab2:
    st.subheader("Model Performance Metrics")
    c1, c2 = st.columns(2)
    c1.metric("ROC-AUC Score", f"{roc_auc:.4f}", "Higher is better (max 1.0)")
    c2.metric("PR-AUC Score",  f"{pr_auc:.4f}",  "Key metric for imbalanced data")
    st.markdown("---")

    y_pred_binary = (decision_df['risk_score'] >= decision_df['risk_score'].quantile(0.995)).astype(int)
    cm = confusion_matrix(decision_df['actual_fraud'], y_pred_binary)
    fig = px.imshow(cm,
                    labels=dict(x="Predicted", y="Actual"),
                    x=['Genuine', 'Fraud'], y=['Genuine', 'Fraud'],
                    text_auto=True, color_continuous_scale='Blues',
                    title='Confusion Matrix')
    fig.update_layout(paper_bgcolor='#0B1220', font_color='white')
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Fraud Capture by Decision")
    ct = pd.crosstab(decision_df['decision'], decision_df['actual_fraud'])
    ct.columns = ['Genuine', 'Fraud']
    st.dataframe(ct.reset_index(), use_container_width=True)

# ══════════════════════════════════
# TAB 3 — COST ANALYSIS
# ══════════════════════════════════
with tab3:
    st.subheader("Business Cost Analysis")
    c1, c2, c3 = st.columns(3)
    c1.metric("Baseline Cost (No System)", f"${baseline_cost:,.0f}")
    c2.metric("System Cost",               f"${system_cost:,.0f}")
    c3.metric("Net Savings",               f"${net_savings:,.0f}")
    st.markdown("---")

    categories = ['Missed Fraud (FN)', 'Wrongly Blocked (FP)', 'Review Cost']
    costs = [
        fraud_missed * fn_cost,
        decision_df[(decision_df.actual_fraud==0) & (decision_df.decision=='Block')].shape[0]  * fp_cost,
        decision_df[(decision_df.actual_fraud==0) & (decision_df.decision=='Review')].shape[0] * 2
    ]
    fig = px.bar(x=categories, y=costs, title='Cost Breakdown',
                 color=categories,
                 color_discrete_sequence=['#ef4444', '#f59e0b', '#3b82f6'])
    fig.update_layout(paper_bgcolor='#0B1220', plot_bgcolor='#1a2744',
                      font_color='white', showlegend=False, yaxis_title='Cost ($)')
    st.plotly_chart(fig, use_container_width=True)

    fig2 = go.Figure(go.Bar(
        x=['Baseline (No System)', 'With Fraud Detector'],
        y=[baseline_cost, system_cost],
        marker_color=['#ef4444', '#22c55e' if net_savings >= 0 else '#ef4444'],
        text=[f'${baseline_cost:,.0f}', f'${system_cost:,.0f}'],
        textposition='outside'
    ))
    fig2.update_layout(title='Baseline vs System Cost',
                       paper_bgcolor='#0B1220', plot_bgcolor='#1a2744',
                       font_color='white', yaxis_title='Total Cost ($)')
    st.plotly_chart(fig2, use_container_width=True)

# ══════════════════════════════════
# TAB 4 — TRANSACTIONS
# ══════════════════════════════════
with tab4:
    st.subheader("Transaction Risk Table")
    f1, f2 = st.columns(2)
    with f1:
        dec_filter = st.multiselect("Filter by Decision",
                                    ['Block', 'Review', 'Approve'],
                                    default=['Block', 'Review'])
    with f2:
        fraud_filter = st.selectbox("Filter by Actual Fraud",
                                    ['All', 'Fraud Only', 'Genuine Only'])

    disp = decision_df[['actual_fraud', 'risk_score', 'decision']].copy()
    disp['risk_score'] = disp['risk_score'].round(4)
    disp.columns = ['Actual Fraud', 'Risk Score', 'Decision']

    if dec_filter:
        disp = disp[disp['Decision'].isin(dec_filter)]
    if fraud_filter == 'Fraud Only':
        disp = disp[disp['Actual Fraud'] == 1]
    elif fraud_filter == 'Genuine Only':
        disp = disp[disp['Actual Fraud'] == 0]

    st.dataframe(disp.sort_values('Risk Score', ascending=False).head(500),
                 use_container_width=True, height=400)

# ══════════════════════════════════
# TAB 5 — LIVE PREDICTION
# ══════════════════════════════════
with tab5:
    st.subheader("🔮 Predict a Single Transaction")
    st.markdown("Enter transaction details to get a real-time fraud risk score.")

    col1, col2, col3 = st.columns(3)
    with col1:
        amount = st.number_input("Transaction Amount ($)", min_value=0.0, value=150.0, step=10.0)
    with col2:
        v1 = st.number_input("V1", value=-1.36)
        v2 = st.number_input("V2", value=-0.07)
        v3 = st.number_input("V3", value=2.54)
        v4 = st.number_input("V4", value=1.38)
    with col3:
        v5 = st.number_input("V5", value=-0.34)
        v6 = st.number_input("V6", value=0.46)
        v7 = st.number_input("V7", value=0.24)
        v8 = st.number_input("V8", value=0.10)

    if st.button("🔍 Analyze Transaction", type="primary"):
        log_amount = np.log1p(amount)
        arb        = amount_risk_band(amount)
        amount_dev = (amount - amount_mean) / amount_std
        rolling    = 0.001

        features = np.array([[v1, v2, v3, v4, v5, v6, v7, v8,
                               0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                               0, 0, 0, 0, 0, 0, 0, 0,
                               log_amount, arb, amount_dev, rolling]])

        score = model.predict_proba(features)[0][1]
        block_cut  = np.percentile(decision_df['risk_score'], 99.5)
        review_cut = np.percentile(decision_df['risk_score'], 98.0)

        if score >= block_cut:
            label = "🔴 BLOCK";  color = "#ef4444"
        elif score >= review_cut:
            label = "🟡 REVIEW"; color = "#f59e0b"
        else:
            label = "🟢 APPROVE"; color = "#22c55e"

        st.markdown("---")
        r1, r2 = st.columns(2)
        r1.metric("Risk Score", f"{score:.4f}")
        r2.markdown(f"<h2 style='color:{color}'>{label}</h2>", unsafe_allow_html=True)

        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=score * 100,
            title={'text': "Fraud Risk %", 'font': {'color': 'white'}},
            gauge={
                'axis':  {'range': [0, 100], 'tickcolor': 'white'},
                'bar':   {'color': color},
                'steps': [
                    {'range': [0,  30], 'color': '#1a3a1a'},
                    {'range': [30, 70], 'color': '#3a3a1a'},
                    {'range': [70,100], 'color': '#3a1a1a'},
                ],
            },
            number={'suffix': '%', 'font': {'color': 'white'}}
        ))
        fig.update_layout(paper_bgcolor='#0B1220', font_color='white', height=300)
        st.plotly_chart(fig, use_container_width=True)

st.markdown("---")
st.caption("Bank Fraud Detection Capstone Project | Random Forest + SMOTE")
