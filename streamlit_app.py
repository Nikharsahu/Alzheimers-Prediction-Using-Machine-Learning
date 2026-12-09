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


# ----------------------------- DARK DESIGN SYSTEM -----------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');

:root {
    --ink: #F1F5F9;
    --muted: #B6C3D3;
    --line: #334155;
    --panel: #17263C;
    --canvas: #0B1424;
    --teal: #14B8A6;
    --blue: #60A5FA;
}

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background: linear-gradient(180deg, #0B1424 0%, #111F33 100%) !important;
    color: #F1F5F9 !important;
}

.block-container {
    max-width: 1500px;
    padding-top: 1.35rem;
    padding-bottom: 3rem;
}

/* Main content text */
.stApp p, .stApp label, .stApp [data-testid="stMarkdownContainer"],
.stApp [data-testid="stWidgetLabel"], .stApp [data-testid="stCaptionContainer"] {
    color: #E2E8F0 !important;
    opacity: 1 !important;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: #08111F !important;
}
[data-testid="stSidebar"] * {
    color: #F1F5F9 !important;
    opacity: 1 !important;
}
[data-testid="stSidebar"] [data-testid="stRadio"] label {
    padding: .48rem .65rem;
    border-radius: 9px;
}
[data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
    background: #1E354F !important;
}

/* Brand */
.brand { display:flex; align-items:center; gap:12px; margin:0 0 1.25rem; }
.brand-mark {
    width:45px; height:45px; border-radius:14px;
    background:linear-gradient(135deg,#14B8A6,#3B82F6);
    display:flex; align-items:center; justify-content:center;
    font-size:23px; box-shadow:0 8px 20px #14b8a633;
}
.brand-name { font:800 1.12rem Manrope,sans-serif; color:#FFFFFF !important; letter-spacing:-.03em; }
.brand-sub { font-size:.72rem; color:#A8B8CC !important; margin-top:2px; }

/* Hero and headings */
.hero {
    background:linear-gradient(115deg,#10243F 0%,#173D60 55%,#176C78 100%);
    border-radius:22px; padding:1.7rem 2rem; color:#FFFFFF;
