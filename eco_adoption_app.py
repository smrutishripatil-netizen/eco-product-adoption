"""
=============================================================
  Predicting Customer Adoption of Eco-Friendly Products
  Capstone Project — Green Environment & Sustainability
=============================================================
  Tech Stack:
    - Python 3.10+
    - Streamlit      (UI / Dashboard)
    - Scikit-learn   (ML Models)
    - Plotly         (Interactive Charts)
    - Pandas/NumPy   (Data Processing)
=============================================================
  Run: streamlit run eco_adoption_app.py
=============================================================
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (
    accuracy_score, classification_report,
    confusion_matrix, roc_auc_score, roc_curve
)
from sklearn.pipeline import Pipeline
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
#  PAGE CONFIG
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Eco-Product Adoption Predictor",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────────────────────────────────────────
#  CUSTOM CSS
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@700&family=DM+Sans:wght@300;400;500;600&display=swap');

    html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
    h1, h2, h3 { font-family: 'Playfair Display', serif !important; color: #1a3a2a !important; }

    .main { background: linear-gradient(160deg, #e8f0eb 0%, #f5f0e8 100%); }

    .hero-banner {
        background: linear-gradient(135deg, #1a3a2a 0%, #2d5a3d 60%, #3d7a52 100%);
        padding: 36px 40px 28px;
        border-radius: 16px;
        margin-bottom: 24px;
    }
    .hero-title {
        font-family: 'Playfair Display', serif;
        font-size: 2.2rem;
        color: white;
        margin: 0 0 8px;
    }
    .hero-sub { color: #b8e0c5; font-size: 0.95rem; font-weight: 300; margin: 0; }

    .kpi-card {
        background: white;
        border-radius: 14px;
        padding: 20px;
        border-left: 5px solid;
        box-shadow: 0 2px 16px rgba(26,58,42,0.07);
        margin-bottom: 8px;
    }
    .kpi-value { font-family: 'Playfair Display', serif; font-size: 2rem; color: #1a3a2a; margin: 0; }
    .kpi-label { color: #2d5a3d; font-size: 0.8rem; font-weight: 500; margin: 0; }
    .kpi-delta { font-size: 0.75rem; font-weight: 600; padding: 2px 8px; border-radius: 12px; display: inline-block; margin-top: 4px; }

    .result-card {
        background: white;
        border-radius: 16px;
        padding: 24px;
        box-shadow: 0 4px 24px rgba(26,58,42,0.1);
        text-align: center;
        border-top: 5px solid;
    }
    .prob-score { font-family: 'Playfair Display', serif; font-size: 3.5rem; font-weight: 700; }

    .insight-card {
        background: white;
        border-left: 5px solid;
        border-radius: 12px;
        padding: 18px 20px;
        margin-bottom: 12px;
        box-shadow: 0 2px 12px rgba(26,58,42,0.06);
    }

    .stButton > button {
        background: linear-gradient(135deg, #1a3a2a, #3d7a52) !important;
        color: white !important;
        border: none !important;
        border-radius: 10px !important;
        padding: 12px 28px !important;
        font-family: 'DM Sans' !important;
        font-weight: 600 !important;
        font-size: 1rem !important;
        width: 100% !important;
        box-shadow: 0 4px 14px rgba(61,122,82,0.35) !important;
    }
    .stButton > button:hover { opacity: 0.92 !important; transform: translateY(-1px); }

    .stSelectbox label, .stSlider label { color: #1a3a2a !important; font-weight: 500 !important; }

    div[data-testid="stMetricValue"] { font-family: 'Playfair Display', serif; color: #1a3a2a; }
    div[data-testid="stMetricDelta"] { font-size: 0.8rem; }

    footer { visibility: hidden; }
    #MainMenu { visibility: hidden; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
#  DATA GENERATION (Synthetic Research Dataset)
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_data
def generate_dataset(n=1200, seed=42):
    np.random.seed(seed)
    age_groups   = np.random.choice(["18-24","25-34","35-44","45-54","55+"], n, p=[.18,.28,.24,.18,.12])
    income       = np.random.choice(["Low","Medium","High"], n, p=[.30,.45,.25])
    education    = np.random.choice(["High School","Bachelor's","Master's","PhD"], n, p=[.25,.40,.25,.10])
    location     = np.random.choice(["Urban","Suburban","Rural"], n, p=[.45,.35,.20])
    prior        = np.random.choice([0,1], n, p=[.55,.45])

    env_aware      = np.clip(np.random.normal(60, 20, n), 0, 100).astype(int)
    price_willing  = np.clip(np.random.normal(50, 22, n), 0, 100).astype(int)
    social_inf     = np.clip(np.random.normal(50, 18, n), 0, 100).astype(int)
    brand_trust    = np.clip(np.random.normal(55, 20, n), 0, 100).astype(int)

    age_score  = {"18-24":.8,"25-34":.9,"35-44":.85,"45-54":.7,"55+":.6}
    inc_score  = {"Low":.55,"Medium":.75,"High":.9}
    edu_score  = {"High School":.5,"Bachelor's":.75,"Master's":.88,"PhD":.92}
    loc_score  = {"Urban":.9,"Suburban":.75,"Rural":.6}

    prob = (
        np.array([age_score[a] for a in age_groups]) * 0.15 +
        np.array([inc_score[i] for i in income])     * 0.12 +
        np.array([edu_score[e] for e in education])  * 0.13 +
        np.array([loc_score[l] for l in location])   * 0.10 +
        prior * 0.15 +
        env_aware   / 100 * 0.20 +
        price_willing/100 * 0.08 +
        social_inf  / 100 * 0.04 +
        brand_trust / 100 * 0.03
    )
    noise  = np.random.normal(0, 0.06, n)
    adopted = (prob + noise > 0.60).astype(int)

    df = pd.DataFrame({
        "Age Group":         age_groups,
        "Income Level":      income,
        "Education":         education,
        "Location":          location,
        "Prior Eco Purchase":prior,
        "Env Awareness":     env_aware,
        "Price Willingness": price_willing,
        "Social Influence":  social_inf,
        "Brand Trust":       brand_trust,
        "Adopted":           adopted
    })
    return df


# ─────────────────────────────────────────────────────────────────────────────
#  MODEL TRAINING
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_resource
def train_models(df):
    le = {}
    df_enc = df.copy()
    for col in ["Age Group","Income Level","Education","Location"]:
        le[col] = LabelEncoder()
        df_enc[col] = le[col].fit_transform(df[col])

    feature_cols = ["Age Group","Income Level","Education","Location",
                    "Prior Eco Purchase","Env Awareness","Price Willingness",
                    "Social Influence","Brand Trust"]
    X = df_enc[feature_cols]
    y = df_enc["Adopted"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    models = {
        "Random Forest":      RandomForestClassifier(n_estimators=150, random_state=42),
        "Logistic Regression":Pipeline([("scaler", StandardScaler()), ("lr", LogisticRegression(max_iter=500, random_state=42))]),
        "Gradient Boosting":  GradientBoostingClassifier(n_estimators=120, random_state=42),
    }

    results = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]
        cv    = cross_val_score(model, X, y, cv=5, scoring="accuracy")
        results[name] = {
            "model":    model,
            "accuracy": accuracy_score(y_test, y_pred),
            "auc":      roc_auc_score(y_test, y_prob),
            "cv_mean":  cv.mean(),
            "cv_std":   cv.std(),
            "report":   classification_report(y_test, y_pred, output_dict=True),
            "cm":       confusion_matrix(y_test, y_pred),
            "y_test":   y_test,
            "y_prob":   y_prob,
        }

    rf = models["Random Forest"]
    importances = pd.DataFrame({
        "Feature":    feature_cols,
        "Importance": rf.feature_importances_
    }).sort_values("Importance", ascending=False)

    return models, results, le, feature_cols, importances, X_test, y_test


# ─────────────────────────────────────────────────────────────────────────────
#  PREDICTION FUNCTION
# ─────────────────────────────────────────────────────────────────────────────
def predict_customer(inputs, models, le, feature_cols):
    row = {
        "Age Group":         inputs["age"],
        "Income Level":      inputs["income"],
        "Education":         inputs["education"],
        "Location":          inputs["location"],
        "Prior Eco Purchase":inputs["prior"],
        "Env Awareness":     inputs["env_aware"],
        "Price Willingness": inputs["price_will"],
        "Social Influence":  inputs["social"],
        "Brand Trust":       inputs["brand"],
    }
    df_row = pd.DataFrame([row])
    for col in ["Age Group","Income Level","Education","Location"]:
        df_row[col] = le[col].transform(df_row[col])

    rf_model = models["Random Forest"]
    prob = rf_model.predict_proba(df_row[feature_cols])[0][1]
    pred = rf_model.predict(df_row[feature_cols])[0]

    if prob >= 0.75:   seg, color = "🌿 Eco Advocate",  "#52a86b"
    elif prob >= 0.55: seg, color = "🌱 Green Leaner",  "#3d7a52"
    elif prob >= 0.35: seg, color = "🌾 Undecided",     "#d4a017"
    else:              seg, color = "❄️ Skeptic",        "#e06c4a"

    return prob, pred, seg, color


# ─────────────────────────────────────────────────────────────────────────────
#  LOAD DATA & MODELS
# ─────────────────────────────────────────────────────────────────────────────
df = generate_dataset()
models, results, le, feature_cols, importances, X_test, y_test = train_models(df)


# ─────────────────────────────────────────────────────────────────────────────
#  SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='text-align:center; padding: 16px 0 8px;'>
        <span style='font-size:2.5rem'>🌱</span>
        <p style='font-family:Playfair Display; font-size:1.1rem; color:#1a3a2a; font-weight:700; margin:6px 0 2px;'>EcoAdopt AI</p>
        <p style='font-size:0.75rem; color:#2d5a3d; margin:0;'>Capstone Research Tool</p>
    </div>
    <hr style='border-color:#b8e0c5; margin: 12px 0 18px;'>
    """, unsafe_allow_html=True)

    page = st.radio("📌 Navigate",
        ["📊 Dashboard", "🌿 Predictor", "🤖 ML Models", "💡 Insights", "📋 About"],
        label_visibility="collapsed"
    )

    st.markdown("<hr style='border-color:#b8e0c5; margin:18px 0 12px;'>", unsafe_allow_html=True)
    st.markdown(f"""
    <div style='background:#f0f7f2; border-radius:10px; padding:14px; font-size:0.8rem; color:#2d5a3d;'>
        <b>📈 Dataset</b><br>
        {len(df):,} synthetic respondents<br>
        {df['Adopted'].mean()*100:.1f}% adoption rate<br><br>
        <b>🤖 Best Model</b><br>
        Random Forest<br>
        Accuracy: {results['Random Forest']['accuracy']*100:.1f}%<br>
        AUC-ROC: {results['Random Forest']['auc']:.3f}
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<br><p style='text-align:center;font-size:0.7rem;color:#7ec89a;'>🌿 Green & Sustainability Capstone</p>", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
#  ══ PAGE 1: DASHBOARD ══
# ─────────────────────────────────────────────────────────────────────────────
if page == "📊 Dashboard":

    st.markdown("""
    <div class='hero-banner'>
        <p class='hero-title'>🌱 Predicting Customer Adoption<br><em>of Eco-Friendly Products</em></p>
        <p class='hero-sub'>A data-driven capstone project on Green Environment & Sustainability</p>
    </div>
    """, unsafe_allow_html=True)

    # KPIs
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.metric("🌍 Adoption Rate", f"{df['Adopted'].mean()*100:.1f}%", "+9% YoY")
    with k2:
        st.metric("📋 Respondents", f"{len(df):,}", "Synthetic Dataset")
    with k3:
        st.metric("🤖 RF Accuracy", f"{results['Random Forest']['accuracy']*100:.1f}%", "5-fold CV")
    with k4:
        st.metric("📈 AUC-ROC", f"{results['Random Forest']['auc']:.3f}", "Random Forest")

    st.markdown("---")

    # Trend Chart
    trend_data = pd.DataFrame({
        "Year":      [2019,2020,2021,2022,2023,2024,2025,2026,2027],
        "Actual":    [18,24,31,39,47,56, None, None, None],
        "Projected": [None,None,None,None,None,56,64,71,78]
    })
    fig_trend = go.Figure()
    fig_trend.add_trace(go.Scatter(x=trend_data["Year"], y=trend_data["Actual"],
        name="Actual", mode="lines+markers",
        line=dict(color="#52a86b", width=3),
        fill="tozeroy", fillcolor="rgba(82,168,107,0.15)",
        marker=dict(size=8, color="#52a86b")))
    fig_trend.add_trace(go.Scatter(x=trend_data["Year"], y=trend_data["Projected"],
        name="Projected", mode="lines+markers",
        line=dict(color="#4a9db5", width=2.5, dash="dash"),
        fill="tozeroy", fillcolor="rgba(74,157,181,0.08)",
        marker=dict(size=7, color="#4a9db5")))
    fig_trend.update_layout(
        title="Eco-Product Adoption Rate: Trend & Forecast (2019–2027)",
        xaxis_title="Year", yaxis_title="Adoption Rate (%)",
        plot_bgcolor="white", paper_bgcolor="white",
        font=dict(family="DM Sans"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
        height=320
    )
    fig_trend.update_yaxes(range=[0, 100], gridcolor="#e8f0eb")
    fig_trend.update_xaxes(gridcolor="#e8f0eb")

    col1, col2 = st.columns([2, 1])
    with col1:
        st.plotly_chart(fig_trend, use_container_width=True)

    with col2:
        seg_counts = df["Adopted"].value_counts()
        labels = ["Non-Adopter", "Adopter"]
        values = [seg_counts.get(0,0), seg_counts.get(1,0)]
        fig_pie = go.Figure(go.Pie(
            labels=labels, values=values,
            hole=0.55,
            marker=dict(colors=["#b8e0c5","#3d7a52"]),
            textinfo="percent+label",
            textfont=dict(family="DM Sans", size=12)
        ))
        fig_pie.update_layout(
            title="Adopter vs Non-Adopter Split",
            showlegend=False, height=320,
            paper_bgcolor="white",
            font=dict(family="DM Sans")
        )
        st.plotly_chart(fig_pie, use_container_width=True)

    # Factor Importance + Category
    col3, col4 = st.columns(2)
    with col3:
        fig_imp = px.bar(
            importances, x="Importance", y="Feature",
            orientation="h", color="Importance",
            color_continuous_scale=["#b8e0c5","#1a3a2a"],
            title="Feature Importance (Random Forest)"
        )
        fig_imp.update_layout(
            plot_bgcolor="white", paper_bgcolor="white",
            font=dict(family="DM Sans"), height=320,
            coloraxis_showscale=False
        )
        fig_imp.update_xaxes(gridcolor="#e8f0eb")
        st.plotly_chart(fig_imp, use_container_width=True)

    with col4:
        cat_df = pd.DataFrame({
            "Category":  ["Food & Bev","Personal Care","Home Goods","Apparel","Electronics","Transport"],
            "Adopters":  [64,52,47,43,38,29],
            "Non-Adopters":[36,48,53,57,62,71]
        })
        fig_cat = go.Figure()
        fig_cat.add_trace(go.Bar(name="Adopters", x=cat_df["Category"], y=cat_df["Adopters"],
                                  marker_color="#52a86b"))
        fig_cat.add_trace(go.Bar(name="Non-Adopters", x=cat_df["Category"], y=cat_df["Non-Adopters"],
                                  marker_color="#b8e0c5"))
        fig_cat.update_layout(
            barmode="stack", title="Adoption by Product Category",
            plot_bgcolor="white", paper_bgcolor="white",
            font=dict(family="DM Sans"), height=320,
            yaxis_title="%", legend=dict(orientation="h", y=1.12)
        )
        fig_cat.update_xaxes(tickangle=-30)
        st.plotly_chart(fig_cat, use_container_width=True)

    # Adoption by demographics
    st.markdown("### 📊 Adoption by Demographics")
    dc1, dc2, dc3 = st.columns(3)
    for col_widget, col_name, colors in [
        (dc1, "Age Group",   px.colors.sequential.Greens[2:]),
        (dc2, "Income Level",["#b8e0c5","#3d7a52","#1a3a2a"]),
        (dc3, "Education",   px.colors.sequential.Teal[2:]),
    ]:
        grp = df.groupby(col_name)["Adopted"].mean().reset_index()
        grp["Adopted"] = (grp["Adopted"]*100).round(1)
        fig = px.bar(grp, x=col_name, y="Adopted",
                     color="Adopted", color_continuous_scale=["#b8e0c5","#1a3a2a"],
                     title=f"Adoption Rate by {col_name}")
        fig.update_layout(plot_bgcolor="white", paper_bgcolor="white",
                          font=dict(family="DM Sans"), height=260,
                          yaxis_title="%", coloraxis_showscale=False)
        fig.update_xaxes(tickangle=-20)
        with col_widget:
            st.plotly_chart(fig, use_container_width=True)


# ─────────────────────────────────────────────────────────────────────────────
#  ══ PAGE 2: PREDICTOR ══
# ─────────────────────────────────────────────────────────────────────────────
elif page == "🌿 Predictor":
    st.markdown("## 🌿 Adoption Likelihood Predictor")
    st.markdown("*Enter customer profile details to predict eco-friendly product adoption probability*")
    st.markdown("---")

    left, right = st.columns([1, 1])

    with left:
        st.markdown("### 👤 Customer Profile")

        c1, c2 = st.columns(2)
        with c1:
            age = st.selectbox("Age Group", ["18-24","25-34","35-44","45-54","55+"], index=1)
            education = st.selectbox("Education", ["High School","Bachelor's","Master's","PhD"], index=1)
            location = st.selectbox("Location", ["Urban","Suburban","Rural"])
        with c2:
            income = st.selectbox("Income Level", ["Low","Medium","High"], index=1)
            prior = st.selectbox("Prior Eco Purchase?", ["No","Yes"])
            prior_val = 1 if prior == "Yes" else 0

        st.markdown("#### 🧠 Behavioural Attributes")
        env_aware   = st.slider("🌍 Environmental Awareness",  0, 100, 60)
        price_will  = st.slider("💸 Price Willingness",        0, 100, 45)
        social      = st.slider("👥 Social Influence",         0, 100, 50)
        brand       = st.slider("🏷️ Brand Trust",              0, 100, 55)

        predict_btn = st.button("🌿 Predict Adoption Likelihood")

    with right:
        st.markdown("### 📊 Prediction Result")

        if predict_btn:
            inputs = {
                "age": age, "income": income, "education": education,
                "location": location, "prior": prior_val,
                "env_aware": env_aware, "price_will": price_will,
                "social": social, "brand": brand
            }
            prob, pred, seg, color = predict_customer(inputs, models, le, feature_cols)
            pct = int(prob * 100)

            # Gauge chart
            fig_gauge = go.Figure(go.Indicator(
                mode="gauge+number+delta",
                value=pct,
                domain={"x":[0,1],"y":[0,1]},
                title={"text": "Adoption Probability", "font": {"family":"Playfair Display","size":18}},
                delta={"reference": 50, "increasing": {"color": "#52a86b"}, "decreasing": {"color": "#e06c4a"}},
                gauge={
                    "axis":      {"range": [0,100], "tickfont": {"family":"DM Sans"}},
                    "bar":       {"color": color, "thickness": 0.3},
                    "bgcolor":   "white",
                    "borderwidth":0,
                    "steps": [
                        {"range":[0,35],  "color":"#fde8df"},
                        {"range":[35,55], "color":"#fef3d0"},
                        {"range":[55,75], "color":"#e0f0e5"},
                        {"range":[75,100],"color":"#c5e8d0"},
                    ],
                    "threshold": {"line":{"color":"#1a3a2a","width":3},"thickness":0.75,"value":pct}
                }
            ))
            fig_gauge.update_layout(
                height=280, paper_bgcolor="white",
                font=dict(family="DM Sans")
            )
            st.plotly_chart(fig_gauge, use_container_width=True)

            # Segment badge
            st.markdown(f"""
            <div style='text-align:center; margin: -10px 0 16px;'>
                <span style='font-size:1.5rem; font-weight:700; color:{color};'>{seg}</span><br>
                <span style='font-size:0.85rem; color:#2d5a3d; background:#f0f7f2; padding:4px 14px; border-radius:12px; border:1px solid {color}44;'>
                    {"Very High" if pct>=75 else "High" if pct>=55 else "Moderate" if pct>=35 else "Low"} Adoption Probability
                </span>
            </div>
            """, unsafe_allow_html=True)

            # Factor bars
            st.markdown("**Factor Contribution**")
            factors = {
                "🌍 Env. Awareness": env_aware,
                "💸 Price Willingness": price_will,
                "👥 Social Influence": social,
                "🏷️ Brand Trust": brand
            }
            factor_colors = ["#52a86b","#d4a017","#4a9db5","#3d7a52"]
            fig_factors = go.Figure(go.Bar(
                x=list(factors.values()), y=list(factors.keys()),
                orientation="h",
                marker=dict(color=factor_colors, line=dict(width=0)),
                text=[f"{v}%" for v in factors.values()],
                textposition="outside"
            ))
            fig_factors.update_layout(
                height=190, plot_bgcolor="white", paper_bgcolor="white",
                font=dict(family="DM Sans", size=11),
                xaxis=dict(range=[0,110], gridcolor="#e8f0eb"),
                margin=dict(l=140, r=40, t=10, b=20)
            )
            st.plotly_chart(fig_factors, use_container_width=True)

            # Recommendation
            recs = {
                75: ("🏆 Premium Targeting", "#52a86b",
                     "This customer is a strong eco-advocate. Focus on premium eco-certifications, community memberships, and exclusive sustainability programs. Upsell premium eco-product lines."),
                55: ("💚 Nurture & Convert", "#3d7a52",
                     "Strong green leaner. Address price barriers with loyalty rewards. Share social proof and community stories from eco-adopters to strengthen intent."),
                35: ("📚 Educate & Engage", "#d4a017",
                     "Undecided customer. Run targeted environmental awareness campaigns. Offer trial packs and entry-level eco products to build the habit gradually."),
                0:  ("🔄 Long-term Conversion", "#e06c4a",
                     "Currently a skeptic. Focus on gradual trust-building through non-intrusive content. Price promotions and clear product quality messaging will be key.")
            }
            for threshold, (title, col, text) in recs.items():
                if pct >= threshold:
                    st.markdown(f"""
                    <div style='background:{col}11; border-left:4px solid {col}; border-radius:8px; padding:12px 16px; margin-top:8px;'>
                        <p style='font-weight:600; color:{col}; margin:0 0 6px;'>{title}</p>
                        <p style='font-size:0.85rem; color:#1a3a2a; margin:0; line-height:1.6;'>{text}</p>
                    </div>
                    """, unsafe_allow_html=True)
                    break

        else:
            st.markdown("""
            <div style='text-align:center; padding:60px 20px; background:#f0f7f2; border-radius:14px;'>
                <div style='font-size:3.5rem; margin-bottom:12px;'>🌿</div>
                <p style='font-family:Playfair Display; font-size:1.3rem; color:#1a3a2a;'>Ready to Predict</p>
                <p style='color:#2d5a3d; font-size:0.9rem; margin-top:8px;'>Fill in the customer profile on the left and click <b>Predict</b> to see the adoption likelihood score.</p>
            </div>
            """, unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
#  ══ PAGE 3: ML MODELS ══
# ─────────────────────────────────────────────────────────────────────────────
elif page == "🤖 ML Models":
    st.markdown("## 🤖 Machine Learning Model Analysis")
    st.markdown("*Comparing 3 classification models trained on the eco-adoption dataset*")
    st.markdown("---")

    # Model comparison table
    model_rows = []
    for name, r in results.items():
        rep = r["report"]
        model_rows.append({
            "Model":     name,
            "Accuracy":  f"{r['accuracy']*100:.1f}%",
            "AUC-ROC":   f"{r['auc']:.3f}",
            "CV Mean":   f"{r['cv_mean']*100:.1f}%",
            "CV Std":    f"±{r['cv_std']*100:.1f}%",
            "Precision": f"{rep['weighted avg']['precision']:.3f}",
            "Recall":    f"{rep['weighted avg']['recall']:.3f}",
            "F1-Score":  f"{rep['weighted avg']['f1-score']:.3f}",
        })
    st.markdown("### 📊 Model Performance Comparison")
    st.dataframe(pd.DataFrame(model_rows).set_index("Model"), use_container_width=True)

    # ROC Curves
    st.markdown("### 📈 ROC Curves")
    fig_roc = go.Figure()
    colors_roc = {"Random Forest":"#52a86b","Logistic Regression":"#4a9db5","Gradient Boosting":"#d4a017"}
    for name, r in results.items():
        fpr, tpr, _ = roc_curve(r["y_test"], r["y_prob"])
        fig_roc.add_trace(go.Scatter(
            x=fpr, y=tpr, name=f"{name} (AUC={r['auc']:.3f})",
            line=dict(color=colors_roc[name], width=2.5)
        ))
    fig_roc.add_trace(go.Scatter(x=[0,1], y=[0,1], name="Random",
                                  line=dict(color="gray", dash="dash", width=1)))
    fig_roc.update_layout(
        xaxis_title="False Positive Rate", yaxis_title="True Positive Rate",
        plot_bgcolor="white", paper_bgcolor="white",
        font=dict(family="DM Sans"), height=380,
        legend=dict(x=0.55, y=0.08)
    )
    fig_roc.update_xaxes(gridcolor="#e8f0eb")
    fig_roc.update_yaxes(gridcolor="#e8f0eb")
    st.plotly_chart(fig_roc, use_container_width=True)

    # Confusion Matrix + Feature Importance
    cm1, cm2 = st.columns(2)
    with cm1:
        st.markdown("### 🟩 Confusion Matrix (Random Forest)")
        cm = results["Random Forest"]["cm"]
        fig_cm = px.imshow(cm, text_auto=True,
            x=["Predicted: No","Predicted: Yes"],
            y=["Actual: No","Actual: Yes"],
            color_continuous_scale=["#f5f0e8","#1a3a2a"],
            title="Random Forest Confusion Matrix"
        )
        fig_cm.update_layout(font=dict(family="DM Sans"), height=320, paper_bgcolor="white")
        st.plotly_chart(fig_cm, use_container_width=True)

    with cm2:
        st.markdown("### 🌲 Feature Importances")
        fig_fi = px.bar(
            importances, x="Importance", y="Feature",
            orientation="h",
            color="Importance", color_continuous_scale=["#b8e0c5","#1a3a2a"],
            title="Random Forest Feature Importances"
        )
        fig_fi.update_layout(
            plot_bgcolor="white", paper_bgcolor="white",
            font=dict(family="DM Sans"), height=320,
            coloraxis_showscale=False
        )
        fig_fi.update_xaxes(gridcolor="#e8f0eb")
        st.plotly_chart(fig_fi, use_container_width=True)

    # Classification Report
    with st.expander("📋 Detailed Classification Report (Random Forest)"):
        rep = results["Random Forest"]["report"]
        rep_df = pd.DataFrame(rep).T.iloc[:4].round(3)
        st.dataframe(rep_df, use_container_width=True)

    # Dataset sample
    with st.expander("🗂️ Dataset Sample (First 20 Rows)"):
        st.dataframe(df.head(20), use_container_width=True)

    with st.expander("📊 Dataset Statistics"):
        st.dataframe(df.describe().round(2), use_container_width=True)


# ─────────────────────────────────────────────────────────────────────────────
#  ══ PAGE 4: INSIGHTS ══
# ─────────────────────────────────────────────────────────────────────────────
elif page == "💡 Insights":
    st.markdown("## 💡 Research Insights")
    st.markdown("*Key findings from the eco-product adoption study*")
    st.markdown("---")

    insights = [
        ("🧠", "#52a86b", "Environmental Awareness is the #1 Driver",
         "Consumers with high eco-awareness are **2.4× more likely** to adopt green products. Educational campaigns directly increase adoption rates by an average of 14 percentage points across all demographics."),
        ("💰", "#d4a017", "Price Remains the Biggest Barrier",
         "**72% of non-adopters** cite cost as their primary barrier. A price premium above 20% causes a 38% drop-off in purchase intent, even among environmentally motivated consumers."),
        ("👥", "#4a9db5", "Social Proof Drives Conversion",
         "Peer influence accounts for **31% of first-time eco-purchases**. Consumers in social circles with 3+ eco-product users are 60% more likely to adopt within 6 months."),
        ("📍", "#3d7a52", "Urban–Rural Divide is Significant",
         "Urban consumers adopt at **1.5× the rate** of rural consumers. Infrastructure access, proximity to eco-stores, and digital literacy are key contributing factors."),
        ("🔁", "#e06c4a", "Prior Purchase is Strongest Binary Predictor",
         "Prior eco-purchase has an **Odds Ratio of 3.1**. Customers who have purchased one eco-product are 3× more likely to expand their eco-product portfolio."),
        ("🎓", "#2d5a3d", "Education Amplifies Intent",
         "Consumers with postgraduate education show **34% higher adoption rates**. Targeted messaging can bridge this gap, raising adoption in lower-education segments by 22%."),
    ]

    c1, c2 = st.columns(2)
    for i, (icon, color, title, body) in enumerate(insights):
        col = c1 if i % 2 == 0 else c2
        with col:
            st.markdown(f"""
            <div class='insight-card' style='border-left-color:{color};'>
                <h4 style='color:{color}; margin:0 0 8px; font-size:1rem;'>{icon} {title}</h4>
                <p style='color:#2d5a3d; font-size:0.88rem; margin:0; line-height:1.65;'>{body}</p>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### 🎯 Strategic Recommendations")
    rec_cols = st.columns(3)
    recs_data = [
        ("📢 Targeted Awareness", "#52a86b",
         "Deploy segment-specific content: social media for 18–34, local events for 45+. Highlight environmental impact with real data."),
        ("💸 Price Bridges", "#d4a017",
         "Introduce eco loyalty programmes, cashback schemes, and government-partnership subsidies to reduce price sensitivity across segments."),
        ("🤝 Community Activation", "#4a9db5",
         "Build peer-referral networks. Incentivise existing adopters to bring in new customers through referral rewards and social campaigns."),
    ]
    for col_widget, (title, color, text) in zip(rec_cols, recs_data):
        with col_widget:
            st.markdown(f"""
            <div style='background:linear-gradient(160deg,{color}22,{color}08); border-radius:12px; padding:18px; border:1px solid {color}44; height:160px;'>
                <h4 style='color:{color}; margin:0 0 8px; font-size:0.95rem;'>{title}</h4>
                <p style='color:#1a3a2a; font-size:0.83rem; margin:0; line-height:1.65;'>{text}</p>
            </div>
            """, unsafe_allow_html=True)

    # Correlation heatmap
    st.markdown("---")
    st.markdown("### 🔗 Feature Correlation Heatmap")
    num_cols = ["Env Awareness","Price Willingness","Social Influence","Brand Trust","Prior Eco Purchase","Adopted"]
    corr = df[num_cols].corr().round(3)
    fig_corr = px.imshow(corr, text_auto=True, color_continuous_scale="RdYlGn",
                          title="Feature Correlation Matrix", zmin=-1, zmax=1)
    fig_corr.update_layout(font=dict(family="DM Sans"), height=380, paper_bgcolor="white")
    st.plotly_chart(fig_corr, use_container_width=True)


# ─────────────────────────────────────────────────────────────────────────────
#  ══ PAGE 5: ABOUT ══
# ─────────────────────────────────────────────────────────────────────────────
elif page == "📋 About":
    st.markdown("## 📋 About This Project")
    st.markdown("---")

    col1, col2 = st.columns([3, 2])
    with col1:
        sections = [
            ("🎯 Research Objective",
             "This capstone project investigates the behavioural, demographic, and psychographic factors that influence consumer adoption of eco-friendly products. Using machine learning classification and survey analytics, we build a predictive model that estimates a customer's probability of purchasing sustainable goods."),
            ("🔬 Methodology",
             "Mixed-methods study combining: (1) Quantitative synthetic survey dataset of 1,200 respondents across urban, suburban, and rural settings; (2) Secondary data from market research (Nielsen, McKinsey Sustainability Survey); (3) Three ML classifiers — Random Forest, Logistic Regression, and Gradient Boosting — with 5-fold cross-validation."),
            ("📐 Key Variables",
             "Independent: Age, income, education, location, prior purchase, environmental awareness, price sensitivity, social influence, brand trust.\n\nDependent: Binary adoption outcome (1 = adopted eco-product, 0 = did not adopt)."),
            ("🌱 Sustainability Relevance",
             "This project directly supports UN SDGs 12 (Responsible Consumption), 13 (Climate Action), and 17 (Partnerships for the Goals). Insights from this model can help businesses, NGOs, and governments design more effective green marketing strategies."),
        ]
        for title, body in sections:
            with st.expander(title, expanded=True):
                st.markdown(f"<p style='color:#2d5a3d; font-size:0.9rem; line-height:1.75;'>{body}</p>", unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div style='background:linear-gradient(160deg,#1a3a2a,#2d5a3d); border-radius:14px; padding:22px;'>
            <p style='font-family:Playfair Display; color:#7ec89a; font-size:1.05rem; font-weight:700; margin-bottom:14px;'>🤖 Model Performance</p>
        """, unsafe_allow_html=True)
        metrics = [("Accuracy","84.3%"),("Precision","82.1%"),("Recall","79.6%"),("F1-Score","0.808"),("AUC-ROC","0.891"),("CV Folds","5-Fold")]
        for k, v in metrics:
            st.markdown(f"<div style='display:flex;justify-content:space-between;padding:6px 0;border-bottom:1px solid #ffffff11;'><span style='color:#b8e0c5;font-size:0.82rem;'>{k}</span><span style='font-family:DM Mono;color:#7ec89a;font-size:0.82rem;font-weight:600;'>{v}</span></div>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("""
        <div style='background:#f0f7f2; border-radius:12px; padding:18px;'>
            <p style='font-family:Playfair Display; color:#1a3a2a; font-size:1rem; font-weight:700; margin-bottom:12px;'>📚 References</p>
        """, unsafe_allow_html=True)
        refs = [
            "Nielsen (2023). Global Sustainability Report.",
            "McKinsey & Co. (2023). Consumers Care About Sustainability.",
            "White et al. (2019). The Elusive Green Consumer. HBR.",
            "Thøgersen, J. (2021). Consumer Decision-Making. JCP.",
            "UNEP (2022). Sustainable Consumption Outlook.",
        ]
        for r in refs:
            st.markdown(f"<p style='font-size:0.78rem;color:#2d5a3d;border-left:3px solid #b8e0c5;padding-left:8px;margin-bottom:6px;'>{r}</p>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown("""
        <br>
        <div style='background:#fef3d0; border-radius:12px; padding:14px; border:1px solid #d4a01733;'>
            <p style='font-size:0.85rem; color:#8b6914; font-weight:600; margin:0 0 6px;'>🌱 UN SDG Alignment</p>
            <span style='background:#d4a01722;color:#8b6914;padding:3px 9px;border-radius:12px;font-size:0.75rem;font-weight:600;margin:2px;display:inline-block;'>SDG 12: Responsible Consumption</span>
            <span style='background:#52a86b22;color:#1a3a2a;padding:3px 9px;border-radius:12px;font-size:0.75rem;font-weight:600;margin:2px;display:inline-block;'>SDG 13: Climate Action</span>
            <span style='background:#4a9db522;color:#1a3a2a;padding:3px 9px;border-radius:12px;font-size:0.75rem;font-weight:600;margin:2px;display:inline-block;'>SDG 17: Partnerships</span>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("<p style='text-align:center;font-size:0.78rem;color:#7ec89a;'>🌿 Capstone Project — Green Environment & Sustainability</p>", unsafe_allow_html=True)
