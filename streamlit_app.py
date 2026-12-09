from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc
from sklearn.model_selection import train_test_split

# ----------------------------- APP CONFIG -----------------------------
st.set_page_config(
    page_title="NeuroInsight | Alzheimer's Classification",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE = Path(__file__).resolve().parent
DATA_PATH = BASE / "alzheimers_disease_data.csv"
ENGINEERED_PATH = BASE / "alzheimers_feature_engineered.csv"
MODEL_PATH = BASE / "alzheimers_best_model.joblib"
FEATURES_PATH = BASE / "alzheimers_model_features.txt"
RESULTS_PATH = BASE / "alzheimers_model_comparison.csv"
METADATA_PATH = BASE / "alzheimers_model_metadata.json"


# ----------------------------- DESIGN SYSTEM -----------------------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');

:root {
    --ink: #17263c;
    --muted: #52647a;
    --line: #e6edf4;
    --panel: #ffffff;
    --canvas: #f5f8fc;
    --teal: #0d9488;
    --blue: #315bce;
}

/* GLOBAL */
html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background: linear-gradient(180deg, #f7faff 0%, #f3f7fb 100%);
    color: var(--ink);
}

.block-container {
    max-width: 1500px;
    padding-top: 1.35rem;
    padding-bottom: 3rem;
}

/* SIDEBAR */
[data-testid="stSidebar"] {
    background: #101f35;
}

[data-testid="stSidebar"] * {
    color: #eaf1fb !important;
    opacity: 1 !important;
}

[data-testid="stSidebar"] [data-testid="stRadio"] label {
    padding: .48rem .65rem;
    border-radius: 9px;
}

[data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
    background: #1d3555;
}

/* BRAND */
.brand {
    display: flex;
    align-items: center;
    gap: 12px;
    margin: 0 0 1.25rem 0;
}

.brand-mark {
    width: 45px;
    height: 45px;
    border-radius: 14px;
    background: linear-gradient(135deg, #0d9488, #315bce);
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 23px;
    box-shadow: 0 8px 20px #0d948833;
}

.brand-name {
    font: 800 1.12rem Manrope, sans-serif;
    color: #fff;
    letter-spacing: -.03em;
}

.brand-sub {
    font-size: .72rem;
    color: #9fb0c8 !important;
    margin-top: 2px;
}

/* HERO */
.hero {
    background: linear-gradient(115deg, #10243f 0%, #173d60 55%, #176c78 100%);
    border-radius: 22px;
    padding: 1.7rem 2rem;
    color: white;
    box-shadow: 0 16px 36px #18395720;
    margin-bottom: 1.2rem;
    position: relative;
    overflow: hidden;
}

.hero:after {
    content: ' ';
    position: absolute;
    width: 260px;
    height: 260px;
    border: 1px solid #ffffff20;
    border-radius: 50%;
    right: -70px;
    top: -130px;
    box-shadow: 0 0 0 28px #ffffff08, 0 0 0 58px #ffffff06;
}

.hero-kicker {
    text-transform: uppercase;
    letter-spacing: .14em;
    font-size: .7rem;
    color: #9ce8df;
    font-weight: 700;
}

.hero h1 {
    font: 800 clamp(1.55rem, 3vw, 2.35rem) Manrope, sans-serif;
    color: #fff;
    margin: .35rem 0 .5rem 0;
    letter-spacing: -.04em;
}

.hero p {
    color: #d4e3ef;
    margin: 0;
    max-width: 760px;
    font-size: .96rem;
}

/* PAGE HEADINGS */
.page-heading {
    font: 800 1.35rem Manrope, sans-serif;
    letter-spacing: -.03em;
    color: #17263c;
    margin: .25rem 0 .15rem;
}

.page-sub {
    color: #52647a !important;
    font-size: .9rem;
    margin-bottom: 1.05rem;
}

/* METRIC CARDS */
div[data-testid="stMetric"] {
    background: #ffffff;
    border: 1px solid #e7edf4;
    border-radius: 15px;
    padding: 1rem 1.05rem;
    box-shadow: 0 5px 18px #233d5b08;
}

div[data-testid="stMetricLabel"],
div[data-testid="stMetricLabel"] p,
[data-testid="stMetricLabel"] label {
    color: #52647a !important;
    opacity: 1 !important;
    font-weight: 700 !important;
}

div[data-testid="stMetricValue"],
div[data-testid="stMetricValue"] > div {
    color: #17263c !important;
    opacity: 1 !important;
    font-family: Manrope, sans-serif;
    font-weight: 800 !important;
}

div[data-testid="stMetricDelta"] {
    opacity: 1 !important;
}

/* GENERAL WIDGET LABELS */
.stApp [data-testid="stWidgetLabel"],
.stApp [data-testid="stWidgetLabel"] p,
.stApp .stSelectbox label,
.stApp .stMultiSelect label,
.stApp .stSlider label,
.stApp .stNumberInput label,
.stApp .stTextInput label,
.stApp .stRadio label,
.stApp .stCheckbox label,
.stApp .stDateInput label,
.stApp .stTextArea label {
    color: #34465d !important;
    opacity: 1 !important;
    font-weight: 600 !important;
}

/* INPUT FIELDS */
.stApp input,
.stApp textarea {
    color: #17263c !important;
    opacity: 1 !important;
}

.stApp input::placeholder,
.stApp textarea::placeholder {
    color: #8795a7 !important;
    opacity: 1 !important;
}

/* SELECT BOX */
.stApp [data-baseweb="select"] {
    color: #17263c !important;
}

.stApp [data-baseweb="select"] * {
    opacity: 1;
}

/* CAPTIONS AND MARKDOWN */
[data-testid="stCaptionContainer"],
[data-testid="stCaptionContainer"] p {
    color: #68788d !important;
    opacity: 1 !important;
}

.stMarkdown p {
    color: #34465d;
    opacity: 1;
}

/* TABS */
.stTabs [data-baseweb="tab"] {
    color: #52647a !important;
    font-weight: 650 !important;
    opacity: 1 !important;
}

.stTabs [aria-selected="true"] {
    color: #0d9488 !important;
    font-weight: 700 !important;
}

.stTabs [data-baseweb="tab-highlight"] {
    background-color: #0d9488 !important;
}

/* CHARTS AND TABLES */
div[data-testid="stPlotlyChart"],
div[data-testid="stDataFrame"] {
    background: #ffffff;
    border: 1px solid #e7edf4;
    border-radius: 15px;
    padding: .35rem;
    box-shadow: 0 5px 18px #233d5b08;
}

/* DATAFRAME */
[data-testid="stDataFrame"] {
    color: #17263c !important;
}

/* BUTTONS */
.stButton button,
.stDownloadButton button,
[data-testid="stFormSubmitButton"] button {
    border-radius: 10px;
    font-weight: 700;
    min-height: 2.65rem;
}

.stButton button[kind="primary"],
[data-testid="stFormSubmitButton"] button[kind="primary"] {
    background: linear-gradient(100deg, #0d9488, #315bce);
    border: 0;
}

/* NOTES */
.note {
    background: #edf7f7;
    border: 1px solid #cfe9e7;
    border-radius: 12px;
    padding: .85rem 1rem;
    color: #285b60;
    font-size: .86rem;
}

.warning-note {
    background: #fff8e8;
    border: 1px solid #f4e3b8;
    border-radius: 12px;
    padding: .85rem 1rem;
    color: #74551a;
    font-size: .86rem;
}

.small-muted {
    color: #52647a !important;
    font-size: .78rem;
    opacity: 1 !important;
}

hr {
    border-color: #e7edf4;
}

/* RESPONSIVE DESIGN */
@media(max-width: 760px) {
    .block-container {
        padding: .8rem .7rem 2rem;
    }

    .hero {
        padding: 1.2rem;
        border-radius: 16px;
    }

    .hero p {
        font-size: .86rem;
    }

    div[data-testid="stHorizontalBlock"] {
        gap: .55rem;
    }
}

/* ===== STREAMLIT TAB VISIBILITY FIX ===== */

/* All tab labels */
.stApp div[data-testid="stTabs"] button[data-baseweb="tab"] {
    color: #34465D !important;
    opacity: 1 !important;
    font-weight: 700 !important;
}

/* Tab text and nested elements */
.stApp div[data-testid="stTabs"] button[data-baseweb="tab"] *,
.stApp div[data-testid="stTabs"] button[data-baseweb="tab"] div,
.stApp div[data-testid="stTabs"] button[data-baseweb="tab"] p {
    color: #34465D !important;
    opacity: 1 !important;
}

/* Selected tab */
.stApp div[data-testid="stTabs"] button[data-baseweb="tab"][aria-selected="true"] {
    color: #0D9488 !important;
    opacity: 1 !important;
}

/* Selected tab nested text */
.stApp div[data-testid="stTabs"] button[data-baseweb="tab"][aria-selected="true"] * {
    color: #0D9488 !important;
    opacity: 1 !important;
}

/* Active tab underline */
.stApp div[data-testid="stTabs"] [data-baseweb="tab-highlight"] {
    background-color: #0D9488 !important;
    height: 3px !important;
}

/* Tab container background */
.stApp div[data-testid="stTabs"] [data-baseweb="tab-list"] {
    background-color: transparent !important;
}

</style>
""", unsafe_allow_html=True)


# ----------------------------- CHART SETTINGS -----------------------------

PLOT_TEMPLATE = "plotly_white"

COLOR_SEQUENCE = [
    "#315bce",
    "#0d9488",
    "#f0a34a",
    "#8b6bd6",
    "#d66b82",
    "#5d7898"
]


# ----------------------------- PAGE TITLE -----------------------------

def page_title(title, subtitle):
    st.markdown(
        f'<div class="page-heading">{title}</div>'
        f'<div class="page-sub">{subtitle}</div>',
        unsafe_allow_html=True
    )


# ----------------------------- CHART STYLING -----------------------------

def chart_style(fig, height=360):
    fig.update_layout(
        template=PLOT_TEMPLATE,
        height=height,
        margin=dict(l=18, r=18, t=55, b=18),
        font=dict(
            family="DM Sans, sans-serif",
            color="#34465d"
        ),
        title=dict(
            font=dict(
                family="Manrope, sans-serif",
                size=16,
                color="#17263c"
            )
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1
        )
    )

    fig.update_xaxes(
        showgrid=False,
        zeroline=False
    )

    fig.update_yaxes(
        gridcolor="#edf1f6",
        zeroline=False
    )

    return fig


# ----------------------------- DATA LOADING -----------------------------

@st.cache_data(show_spinner=False)
def load_csv(path):
    return pd.read_csv(path)


@st.cache_resource(show_spinner=False)
def load_model(path, modified):
    return joblib.load(path)


# ----------------------------- LOAD MODEL ARTIFACTS -----------------------------

def load_artifacts():

    model, features, metadata, error = None, [], {}, None

    try:
        if not MODEL_PATH.exists() or not FEATURES_PATH.exists():
            raise FileNotFoundError(
                "Model or feature-list file is missing."
            )

        model = load_model(
            str(MODEL_PATH),
            MODEL_PATH.stat().st_mtime
        )

        features = [
            x.strip()
            for x in FEATURES_PATH.read_text(
                encoding="utf-8"
            ).splitlines()
            if x.strip()
        ]

        if not features:
            raise ValueError("Feature list is empty.")

        if len(features) != len(set(features)):
            raise ValueError("Feature list contains duplicate names.")

        if getattr(model, "n_features_in_", len(features)) != len(features):
            raise ValueError(
                f"Model expects {getattr(model, 'n_features_in_', '?')} "
                f"features, but the feature file contains {len(features)}."
            )

        if hasattr(model, "feature_names_in_") and list(model.feature_names_in_) != features:
            raise ValueError(
                "Model feature order does not match the feature-list file."
            )

        if METADATA_PATH.exists():
            metadata = json.loads(
                METADATA_PATH.read_text(encoding="utf-8")
            )

            if metadata.get("feature_columns") and metadata["feature_columns"] != features:
                raise ValueError(
                    "Model metadata and feature-list file do not match."
                )

    except Exception as exc:
        error = str(exc)
        model, features = None, []

    return model, features, metadata, error


# ----------------------------- METRIC ROW -----------------------------

def metric_row(items):

    cols = st.columns(len(items))

    for col, (label, value, help_text) in zip(cols, items):
        col.metric(
            label,
            value,
            help=help_text
        )


# ----------------------------- PREDICTION ROW -----------------------------

def make_prediction_row(
    values,
    age,
    bmi,
    gender,
    ethnicity,
    education,
    feature_columns
):

    row = dict(values)

    row["PulsePressure"] = (
        values["SystolicBP"] - values["DiastolicBP"]
    )

    row["TotalCholesterol_HDL_Ratio"] = (
        values["CholesterolTotal"] /
        max(values["CholesterolHDL"], 1)
    )

    age_group = pd.cut(
        [age],
        bins=[59, 69, 79, 89, 100],
        labels=["60-69", "70-79", "80-89", "90+"],
        include_lowest=True
    )[0]

    bmi_category = pd.cut(
        [bmi],
        bins=[0, 18.5, 25, 30, np.inf],
        labels=["Underweight", "Normal", "Overweight", "Obesity"],
        right=False
    )[0]

    row.update({
        "Gender": gender,
        "Ethnicity": ethnicity,
        "EducationLevel": education,
        "AgeGroup": age_group,
        "BMICategory": bmi_category
    })

    frame = pd.get_dummies(
        pd.DataFrame([row]),
        columns=[
            "Gender",
            "Ethnicity",
            "EducationLevel",
            "AgeGroup",
            "BMICategory"
        ],
        drop_first=False,
        dtype=int
    )

    return frame.reindex(
        columns=feature_columns,
        fill_value=0
    )

# ----------------------------- SIDEBAR -----------------------------
with st.sidebar:
    st.markdown("""
    <div class="brand"><div class="brand-mark">🧠</div><div><div class="brand-name">NeuroInsight</div><div class="brand-sub">ML ANALYTICS PLATFORM</div></div></div>
    """, unsafe_allow_html=True)
    selected_page = st.radio(
        "WORKSPACE",
        ["Overview", "Exploratory Analysis", "Model Evaluation", "Prediction Lab", "Data Explorer", "Project Notes"],
        label_visibility="visible",
    )
    st.divider()
    st.markdown("**PROJECT STATUS**")
    st.caption("Dataset · 2,149 records")
    st.caption("Target · Diagnosis (0 / 1)")
    st.caption("Model · Gradient Boosting")
    st.divider()
    st.markdown('<div class="small-muted">ACADEMIC PROJECT • 2026</div>', unsafe_allow_html=True)

# ----------------------------- LOAD DATA -----------------------------
data, engineered = None, None
load_errors = []
if DATA_PATH.exists():
    try: data = load_csv(str(DATA_PATH))
    except Exception as e: load_errors.append(f"Original dataset: {e}")
if ENGINEERED_PATH.exists():
    try: engineered = load_csv(str(ENGINEERED_PATH))
    except Exception as e: load_errors.append(f"Engineered dataset: {e}")
model, feature_columns, metadata, model_error = load_artifacts()
if load_errors:
    for err in load_errors: st.error(err)

# ----------------------------- GLOBAL HEADER -----------------------------
st.markdown("""
<div class="hero">
 <div class="hero-kicker">ALZHEIMER'S DISEASE • CLASSIFICATION PROJECT</div>
 <h1>From patient data to explainable model insights.</h1>
 <p>An interactive analytics workspace for exploring the supplied dataset, reviewing classification performance, and demonstrating a machine-learning prediction workflow.</p>
</div>
""", unsafe_allow_html=True)
st.markdown('<div class="warning-note">⚕️ <b>Academic-use notice:</b> This is a dataset and model demonstration only. It is not a clinical diagnostic tool and must not be used to diagnose, assess personal medical risk, or guide treatment.</div>', unsafe_allow_html=True)

if model_error:
    with st.expander("Model artifact status", expanded=False):
        st.error(model_error)
        st.caption("Place the matching model, feature-list and metadata files in the same folder as this Streamlit app.")

# ----------------------------- OVERVIEW -----------------------------
if selected_page == "Overview":
    page_title("Project overview", "A high-level view of the dataset, diagnosis labels, and analysis workflow.")
    if data is None:
        st.error("Dataset not found. Add alzheimers_disease_data.csv beside this app.")
        st.stop()
    n = len(data)
    diagnosed = int(data["Diagnosis"].sum())
    prevalence = diagnosed / n * 100 if n else 0
    metric_row([
        ("Patient records", f"{n:,}", "Rows in the supplied dataset"),
        ("Dataset variables", f"{data.shape[1]:,}", "Columns including target and administrative fields"),
        ("Diagnosis label = 1", f"{diagnosed:,}", f"{prevalence:.1f}% of records"),
        ("Data completeness", f"{100*(1-data.isna().sum().sum()/(data.size or 1)):.1f}%", f"{int(data.isna().sum().sum())} missing cells"),
    ])
    st.write("")
    c1, c2 = st.columns([1.05, 1.4], gap="large")
    with c1:
        dist = data["Diagnosis"].map({0: "Label 0", 1: "Label 1"}).value_counts().rename_axis("Diagnosis label").reset_index(name="Patients")
        fig = px.pie(dist, names="Diagnosis label", values="Patients", hole=.68, color="Diagnosis label",
                     color_discrete_map={"Label 0":"#315bce","Label 1":"#0d9488"}, title="Diagnosis label mix")
        fig.update_traces(textposition="inside", textinfo="percent+label", hole=.68)
        chart_style(fig, 330)
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        age_data = data.copy()
        age_data["Diagnosis label"] = age_data["Diagnosis"].map({0:"Label 0",1:"Label 1"})
        fig = px.histogram(age_data, x="Age", color="Diagnosis label", nbins=24, barmode="overlay",
                           opacity=.78, color_discrete_sequence=["#315bce","#0d9488"], title="Age distribution by diagnosis label")
        chart_style(fig, 330)
        st.plotly_chart(fig, use_container_width=True)
    st.markdown("#### Dataset quality snapshot")
    q1,q2,q3,q4 = st.columns(4)
    q1.metric("Missing cells", f"{int(data.isna().sum().sum()):,}")
    q2.metric("Duplicate rows", f"{int(data.duplicated().sum()):,}")
    q3.metric("Unique patient IDs", f"{data['PatientID'].nunique():,}" if "PatientID" in data else "—")
    q4.metric("Age range", f"{data['Age'].min()}–{data['Age'].max()}" if "Age" in data else "—")
    st.markdown("#### Project pipeline")
    phases = [
        ("01","Business understanding","Define the classification objective and target label."),
        ("02","Exploratory analysis","Review distributions, relationships and data quality."),
        ("03","Feature engineering","Create derived variables and encode categorical fields."),
        ("04","Model development","Compare classification algorithms using evaluation metrics."),
        ("05","Deployment","Present interactive charts and a prediction demonstration."),
    ]
    for num, title, desc in phases:
        with st.container(border=True):
            a,b = st.columns([.12,.88])
            a.markdown(f"### <span style='color:#0d9488'>{num}</span>", unsafe_allow_html=True)
            b.markdown(f"**{title}**  \n<span class='small-muted'>{desc}</span>", unsafe_allow_html=True)


# ----------------------------- EXPLORATORY ANALYSIS -----------------------------
elif selected_page == "Exploratory Analysis":

    page_title(
        "Exploratory data analysis",
        "Explore the distribution, group differences, correlations and quality of the original dataset."
    )

    if data is None:
        st.error("Original dataset is missing.")
        st.stop()

    numerical = [
        c for c in data.select_dtypes(include=np.number).columns
        if c not in ["PatientID", "Diagnosis"]
    ]

    categorical = [
        c for c in [
            "Gender", "Ethnicity", "EducationLevel", "Smoking",
            "FamilyHistoryAlzheimers", "CardiovascularDisease",
            "Diabetes", "Depression", "HeadInjury", "Hypertension",
            "MemoryComplaints", "BehavioralProblems", "Confusion",
            "Disorientation", "PersonalityChanges",
            "DifficultyCompletingTasks", "Forgetfulness"
        ] if c in data.columns
    ]

    # Custom tab text color
    st.markdown("""
    <style>
    .stTabs [data-baseweb="tab"] {
        color: #000000 !important;
        font-weight: 600;
    }

    .stTabs [aria-selected="true"] {
        color: #FFFFFF !important;
    }

    .stTabs [data-baseweb="tab-highlight"] {
        background-color: #000000 !important;
    }
    </style>
    """, unsafe_allow_html=True)

    tab1, tab2, tab3, tab4 = st.tabs([
        "Distributions",
        "Group comparison",
        "Relationships",
        "Data quality"
    ])

    # TAB 1: DISTRIBUTIONS
    with tab1:
        c1, c2 = st.columns(2)

        with c1:
            feature = st.selectbox("Numerical variable", numerical, key="eda_num")

            fig = px.histogram(
                data, x=feature, color="Diagnosis",
                marginal="box", barmode="overlay", opacity=.72,
                color_discrete_sequence=["#315bce", "#0d9488"],
                title=f"{feature}: distribution by label"
            )
            chart_style(fig, 390)
            st.plotly_chart(fig, use_container_width=True)

        with c2:
            cat = st.selectbox(
                "Categorical / binary variable", categorical, key="eda_cat"
            )

            counts = (
                data[cat].astype(str).value_counts()
                .sort_index().rename_axis(cat).reset_index(name="Count")
            )

            fig = px.bar(
                counts, x=cat, y="Count", text="Count",
                color=cat, color_discrete_sequence=COLOR_SEQUENCE,
                title=f"{cat}: record counts"
            )
            chart_style(fig, 390)
            st.plotly_chart(fig, use_container_width=True)

        if categorical:
            rate = (
                data.groupby(cat, dropna=False)["Diagnosis"]
                .mean().mul(100).reset_index(name="Label 1 (%)")
            )

            fig = px.bar(
                rate, x=cat, y="Label 1 (%)", text_auto=".1f",
                title=f"Share of label 1 within each {cat} group",
                color_discrete_sequence=["#0d9488"]
            )
            chart_style(fig, 330)
            st.plotly_chart(fig, use_container_width=True)

    # TAB 2: GROUP COMPARISON
    with tab2:
        c1, c2 = st.columns(2)

        with c1:
            compare = st.selectbox(
                "Compare numerical feature", numerical, key="eda_box"
            )

            fig = px.box(
                data, x="Diagnosis", y=compare, color="Diagnosis",
                points="outliers",
                color_discrete_sequence=["#315bce", "#0d9488"],
                title=f"{compare} by diagnosis label"
            )
            chart_style(fig, 390)
            st.plotly_chart(fig, use_container_width=True)

        with c2:
            cat2 = st.selectbox(
                "Compare groups", categorical, key="eda_group"
            )

            group_summary = (
                data.groupby(cat2)["Diagnosis"]
                .agg(["count", "mean"]).reset_index()
            )
            group_summary["Label 1 (%)"] = group_summary["mean"] * 100

            fig = px.bar(
                group_summary, x=cat2, y="Label 1 (%)",
                text_auto=".1f",
                color_discrete_sequence=["#315bce"],
                title=f"Label 1 percentage by {cat2}"
            )
            chart_style(fig, 390)
            st.plotly_chart(fig, use_container_width=True)

        st.caption(
            "Group percentages describe this dataset; "
            "they do not imply that a variable causes a diagnosis."
        )

    # TAB 3: RELATIONSHIPS
    with tab3:
        corr = (
            data.select_dtypes(include=np.number)
            .drop(columns=["PatientID"], errors="ignore")
            .corr()
        )

        target_corr = (
            corr["Diagnosis"].drop("Diagnosis")
            .abs().sort_values(ascending=False).head(12).index.tolist()
        )

        fig = px.imshow(
            corr.loc[target_corr + ["Diagnosis"], target_corr + ["Diagnosis"]],
            text_auto=".2f",
            color_continuous_scale="RdBu_r",
            zmin=-1, zmax=1, aspect="auto",
            title="Correlation heatmap: strongest target-related numeric features"
        )
        chart_style(fig, 570)
        st.plotly_chart(fig, use_container_width=True)

        corr_rank = corr["Diagnosis"].drop("Diagnosis").sort_values()

        corr_df = pd.concat([
            corr_rank.head(8),
            corr_rank.tail(8)
        ]).reset_index()

        corr_df.columns = [
            "Feature", "Correlation with Diagnosis"
        ]

        fig = px.bar(
            corr_df,
            x="Correlation with Diagnosis",
            y="Feature",
            orientation="h",
            color="Correlation with Diagnosis",
            color_continuous_scale="RdBu_r",
            title="Features with strongest positive and negative correlations"
        )
        chart_style(fig, 440)
        st.plotly_chart(fig, use_container_width=True)

    # TAB 4: DATA QUALITY
    with tab4:
        miss = data.isna().sum().sort_values(ascending=False)
        miss = (
            miss[miss > 0]
            .rename_axis("Feature")
            .reset_index(name="Missing cells")
        )

        c1, c2 = st.columns(2)

        with c1:
            if miss.empty:
                st.success("No missing values were found in the supplied dataset.")
            else:
                fig = px.bar(
                    miss, x="Feature", y="Missing cells",
                    title="Missing values by feature",
                    color_discrete_sequence=["#d66b82"]
                )
                chart_style(fig, 360)
                st.plotly_chart(fig, use_container_width=True)

        with c2:
            quality = pd.DataFrame({
                "Check": [
                    "Rows", "Columns", "Duplicate rows", "Missing cells"
                ],
                "Value": [
                    len(data),
                    data.shape[1],
                    int(data.duplicated().sum()),
                    int(data.isna().sum().sum())
                ]
            })

            fig = px.bar(
                quality, x="Check", y="Value", text="Value",
                title="Dataset quality summary",
                color_discrete_sequence=["#0d9488"]
            )
            chart_style(fig, 360)
            st.plotly_chart(fig, use_container_width=True)

        st.dataframe(
            data.describe(include="all").T,
            use_container_width=True
        )

# ----------------------------- MODEL EVALUATION -----------------------------
elif selected_page == "Model Evaluation":
    page_title("Model evaluation", "Compare candidate classifiers and inspect the selected model's evaluation diagnostics.")
    if RESULTS_PATH.exists():
        results=load_csv(str(RESULTS_PATH))
        metrics=[c for c in ["Accuracy","Precision","Recall","F1 Score","ROC-AUC"] if c in results.columns]
        if metrics:
            long=results.melt(id_vars="Model",value_vars=metrics,var_name="Metric",value_name="Score")
            fig=px.bar(long,x="Model",y="Score",color="Metric",barmode="group",range_y=[0,1.05],
                       color_discrete_sequence=COLOR_SEQUENCE,title="Classification model comparison")
            chart_style(fig,420); st.plotly_chart(fig,use_container_width=True)
        st.dataframe(results.style.format({m:"{:.1%}" for m in metrics}),use_container_width=True)
        if "Model" in results and len(results):
            best=results.sort_values("ROC-AUC",ascending=False).iloc[0]
            metric_row([("Top model",str(best["Model"]),None),("Accuracy",f"{best['Accuracy']:.1%}",None),
                        ("F1 score",f"{best['F1 Score']:.1%}",None),("ROC-AUC",f"{best['ROC-AUC']:.1%}",None)])
    else:
        st.info("Model comparison CSV not found. Run the model-building notebook to create it.")
    if model is not None and engineered is not None:
        X=engineered.drop(columns=["Diagnosis"])
        y=engineered["Diagnosis"].astype(int)
        if list(X.columns)==feature_columns:
            X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=.20,random_state=42,stratify=y)
            pred=model.predict(X_test)
            prob=model.predict_proba(X_test)[:,1] if hasattr(model,"predict_proba") else None
            st.markdown("#### Hold-out diagnostics")
            cm=confusion_matrix(y_test,pred,labels=[0,1])
            c1,c2=st.columns(2)
            with c1:
                fig=px.imshow(cm,text_auto=True,x=["Predicted 0","Predicted 1"],y=["Actual 0","Actual 1"],
                              color_continuous_scale="Blues",title="Confusion matrix")
                chart_style(fig,360); st.plotly_chart(fig,use_container_width=True)
            with c2:
                if prob is not None:
                    fpr,tpr,_=roc_curve(y_test,prob); score=auc(fpr,tpr)
                    fig=go.Figure()
                    fig.add_trace(go.Scatter(x=fpr,y=tpr,mode="lines",name=f"Model AUC {score:.3f}",line=dict(width=3,color="#0d9488")))
                    fig.add_trace(go.Scatter(x=[0,1],y=[0,1],mode="lines",name="No-skill reference",line=dict(dash="dash",color="#9aa8b8")))
                    fig.update_layout(title="ROC curve",xaxis_title="False positive rate",yaxis_title="True positive rate")
                    chart_style(fig,360); st.plotly_chart(fig,use_container_width=True)
            report=classification_report(y_test,pred,output_dict=True,zero_division=0)
            st.markdown("#### Classification report")
            st.dataframe(pd.DataFrame(report).T,use_container_width=True)
        else:
            st.warning("Engineered dataset feature order does not match the saved model schema. Re-run the fixed model notebook.")
    if model is not None and feature_columns:
        estimator=model
        if hasattr(model,"named_steps"): estimator=model.named_steps.get("model",model)
        values=getattr(estimator,"feature_importances_",None)
        if values is None and hasattr(estimator,"coef_"): values=np.abs(estimator.coef_[0])
        if values is not None and len(values)==len(feature_columns):
            imp=pd.DataFrame({"Feature":feature_columns,"Importance":values}).nlargest(18,"Importance").sort_values("Importance")
            fig=px.bar(imp,x="Importance",y="Feature",orientation="h",color="Importance",color_continuous_scale="Tealgrn",title="Top model feature importances")
            chart_style(fig,520); st.plotly_chart(fig,use_container_width=True)
    st.markdown('<div class="warning-note">Interpretation note: feature importance indicates how the fitted model uses variables; it is not evidence of causation. Cognitive and symptom fields may create target leakage if recorded at or after diagnosis.</div>',unsafe_allow_html=True)

# ----------------------------- PREDICTION LAB -----------------------------
elif selected_page == "Prediction Lab":
    page_title("Prediction lab", "A structured input form to demonstrate how the saved classifier receives patient-like data.")
    if model is None or not feature_columns:
        st.error("A valid model is not available. Check the model, feature-list and metadata files."); st.stop()
    st.markdown('<div class="note">Enter values that follow the ranges and coding used in the training dataset. This form demonstrates model mechanics only; its output is not a medical assessment.</div>',unsafe_allow_html=True)
    with st.form("prediction_form"):
        st.markdown("#### 1 · Demographics")
        a,b,c,d=st.columns(4)
        age=a.slider("Age",60,90,70)
        gender=b.selectbox("Gender", [0,1],format_func=lambda x:"Male (0)" if x==0 else "Female (1)")
        ethnicity=c.selectbox("Ethnicity",[0,1,2,3],format_func=lambda x:["Caucasian (0)","African American (1)","Asian (2)","Other (3)"][x])
        education=d.selectbox("Education level",[0,1,2,3],format_func=lambda x:["None (0)","High school (1)","Bachelor's (2)","Higher education (3)"][x])
        st.markdown("#### 2 · Lifestyle")
        a,b,c,d,e=st.columns(5)
        bmi=a.number_input("BMI",min_value=15.0,max_value=40.0,value=25.0,step=.1)
        smoking=b.selectbox("Smoking",[0,1],format_func=lambda x:"No (0)" if x==0 else "Yes (1)")
        alcohol=c.number_input("Alcohol consumption",0.0,20.0,0.0,step=.5)
        activity=d.number_input("Physical activity",0.0,10.0,3.0,step=.5)
        diet=e.number_input("Diet quality",0.0,10.0,5.0,step=.5)
        a,b=st.columns(2)
        sleep=a.number_input("Sleep quality",4.0,10.0,7.0,step=.5)
        st.markdown("#### 3 · Medical history")
        medical_names=["FamilyHistoryAlzheimers","CardiovascularDisease","Diabetes","Depression","HeadInjury","Hypertension"]
        labels=["Family history of Alzheimer's","Cardiovascular disease","Diabetes","Depression","Head injury","Hypertension"]
        med_cols=st.columns(3)
        medical={}
        for i,(name,label) in enumerate(zip(medical_names,labels)):
            medical[name]=med_cols[i%3].selectbox(label,[0,1],format_func=lambda x:"No (0)" if x==0 else "Yes (1)",key="med_"+name)
        st.markdown("#### 4 · Clinical measurements")
        a,b,c,d=st.columns(4)
        systolic=a.number_input("Systolic BP",90,180,120)
        diastolic=b.number_input("Diastolic BP",60,120,80)
        total=c.number_input("Total cholesterol",150.0,300.0,200.0)
        ldl=d.number_input("LDL cholesterol",50.0,200.0,100.0)
        a,b,c=st.columns(3)
        hdl=a.number_input("HDL cholesterol",20.0,100.0,50.0)
        triglycerides=b.number_input("Triglycerides",50.0,400.0,150.0)
        mmse=c.number_input("MMSE",0.0,30.0,25.0,step=.5)
        st.markdown("#### 5 · Cognitive, functional and symptom indicators")
        a,b,c=st.columns(3)
        functional=a.number_input("Functional assessment",0.0,10.0,7.0,step=.5)
        memory=b.selectbox("Memory complaints",[0,1],format_func=lambda x:"No (0)" if x==0 else "Yes (1)")
        behavioral=c.selectbox("Behavioral problems",[0,1],format_func=lambda x:"No (0)" if x==0 else "Yes (1)")
        a,b,c=st.columns(3)
        adl=a.number_input("ADL",0.0,10.0,8.0,step=.5)
        confusion=b.selectbox("Confusion",[0,1],format_func=lambda x:"No (0)" if x==0 else "Yes (1)")
        disorientation=c.selectbox("Disorientation",[0,1],format_func=lambda x:"No (0)" if x==0 else "Yes (1)")
        a,b=st.columns(2)
        personality=a.selectbox("Personality changes",[0,1],format_func=lambda x:"No (0)" if x==0 else "Yes (1)")
        difficulty=b.selectbox("Difficulty completing tasks",[0,1],format_func=lambda x:"No (0)" if x==0 else "Yes (1)")
        forgetfulness=st.selectbox("Forgetfulness",[0,1],format_func=lambda x:"No (0)" if x==0 else "Yes (1)")
        submitted=st.form_submit_button("Run classification demonstration",type="primary",use_container_width=True)
    if submitted:
        values={
            "Age":age,"BMI":bmi,"Smoking":smoking,"AlcoholConsumption":alcohol,"PhysicalActivity":activity,
            "DietQuality":diet,"SleepQuality":sleep,**medical,"SystolicBP":systolic,"DiastolicBP":diastolic,
            "CholesterolTotal":total,"CholesterolLDL":ldl,"CholesterolHDL":hdl,
            "CholesterolTriglycerides":triglycerides,"MMSE":mmse,"FunctionalAssessment":functional,
            "MemoryComplaints":memory,"BehavioralProblems":behavioral,"ADL":adl,"Confusion":confusion,
            "Disorientation":disorientation,"PersonalityChanges":personality,
            "DifficultyCompletingTasks":difficulty,"Forgetfulness":forgetfulness,
        }
        try:
            input_frame=make_prediction_row(values,age,bmi,gender,ethnicity,education,feature_columns)
            if list(input_frame.columns)!=feature_columns: raise ValueError("Input schema mismatch.")
            predicted=int(model.predict(input_frame)[0])
            probability=float(model.predict_proba(input_frame)[0,1])
            st.session_state["last_prediction"]={"class":predicted,"probability":probability,"input":input_frame}
        except Exception as e:
            st.error(f"Prediction could not be generated: {e}")
    if "last_prediction" in st.session_state:
        result=st.session_state["last_prediction"]
        st.markdown("#### Demonstration output")
        m1,m2=st.columns(2)
        m1.metric("Predicted dataset label",f"Class {result['class']}")
        m2.metric("Model score for class 1",f"{result['probability']:.1%}")
        st.progress(min(max(result["probability"],0.0),1.0))
        if result["class"]==1:
            st.warning("The model assigned this input to dataset class 1.")
        else:
            st.info("The model assigned this input to dataset class 0.")
        with st.expander("View encoded model input"):
            st.dataframe(result["input"],use_container_width=True)
        st.caption("The score is a model output for this dataset and is not an individual's probability of having Alzheimer's disease.")


# ----------------------------- DATA EXPLORER -----------------------------
elif selected_page == "Data Explorer":

    page_title(
        "Data explorer",
        "Filter, inspect and export rows from the original dataset."
    )

    if data is None:
        st.error("Original dataset is missing.")
        st.stop()

    filtered = data.copy()

    c1, c2, c3 = st.columns(3)

    if "Diagnosis" in filtered.columns:
        diagnosis_options = sorted(
            filtered["Diagnosis"].dropna().unique().tolist()
        )

        chosen = c1.multiselect(
            "Diagnosis label",
            diagnosis_options,
            default=diagnosis_options
        )

        filtered = filtered[filtered["Diagnosis"].isin(chosen)]

    if "Age" in filtered.columns and not filtered.empty:
        lo = int(filtered["Age"].min())
        hi = int(filtered["Age"].max())

        age_range = c2.slider(
            "Age range",
            min_value=lo,
            max_value=hi,
            value=(lo, hi),
            step=1
        )

        filtered = filtered[
            filtered["Age"].between(age_range[0], age_range[1])
        ]

    if "Gender" in filtered.columns:
        gender_options = sorted(
            filtered["Gender"].dropna().unique().tolist()
        )

        genders = c3.multiselect(
            "Gender code",
            gender_options,
            default=gender_options
        )

        filtered = filtered[filtered["Gender"].isin(genders)]

    st.metric("Records after filters", f"{len(filtered):,}")

    st.dataframe(
        filtered,
        use_container_width=True,
        height=460
    )

    st.download_button(
        "Download filtered data (CSV)",
        filtered.to_csv(index=False).encode("utf-8"),
        "alzheimers_filtered_data.csv",
        "text/csv"
    )

    st.caption(
        "The confidential DoctorInCharge field is present in the source file; "
        "avoid sharing identifiable or confidential information."
    )

# ----------------------------- PROJECT NOTES -----------------------------
elif selected_page == "Project Notes":
    page_title("Project notes & methodology", "Reference information about the target, data fields, workflow and limitations.")
    left,right=st.columns(2,gap="large")
    with left:
        st.markdown("#### Project objective")
        st.write("Analyse demographic, lifestyle, medical, clinical, cognitive and symptom variables in relation to the supplied Diagnosis label, then demonstrate supervised classification.")
        st.markdown("#### Dataset profile")
        st.write("- 2,149 records in the supplied dataset\n- Target: `Diagnosis` (0 = No, 1 = Yes)\n- `PatientID` is an identifier and should not be used as a predictor\n- `DoctorInCharge` is a confidential field and is excluded from model inputs")
        st.markdown("#### Workflow")
        st.write("Business understanding → EDA → Feature engineering → Model building → Deployment")
    with right:
        st.markdown("#### Model artefacts")
        st.write(f"- Model file: `{MODEL_PATH.name}`\n- Feature schema: `{FEATURES_PATH.name}`\n- Comparison: `{RESULTS_PATH.name}`\n- Engineered data: `{ENGINEERED_PATH.name}`")
        if metadata:
            st.json({k:v for k,v in metadata.items() if k not in ["feature_columns"]})
        st.markdown("#### Important limitations")
        st.write("Correlations do not establish causation. Cognitive and symptom variables may create target leakage if they are measured during or after the diagnosis process. Performance on this dataset does not establish real-world clinical validity, fairness, calibration or generalisability.")
    st.markdown('<div class="warning-note">This application is for educational and portfolio demonstration only. It is not a medical device or clinical decision-support system. Do not use the output for diagnosis, treatment, or healthcare decisions.</div>',unsafe_allow_html=True)

st.divider()
st.markdown('<div class="small-muted">NEUROINSIGHT · ALZHEIMER’S CLASSIFICATION PROJECT · Academic demonstration only</div>',unsafe_allow_html=True)
