    box-shadow:0 16px 36px #00000030; margin-bottom:1.2rem;
    position:relative; overflow:hidden;
}
.hero:after {
    content:' '; position:absolute; width:260px; height:260px;
    border:1px solid #ffffff20; border-radius:50%;
    right:-70px; top:-130px;
    box-shadow:0 0 0 28px #ffffff08,0 0 0 58px #ffffff06;
}
.hero-kicker { text-transform:uppercase; letter-spacing:.14em; font-size:.7rem; color:#9CE8DF !important; font-weight:700; }
.hero h1 { font:800 clamp(1.55rem,3vw,2.35rem) Manrope,sans-serif; color:#FFFFFF !important; margin:.35rem 0 .5rem; letter-spacing:-.04em; }
.hero p { color:#D4E3EF !important; margin:0; max-width:760px; font-size:.96rem; }
.page-heading { font:800 1.35rem Manrope,sans-serif; letter-spacing:-.03em; color:#FFFFFF !important; margin:.25rem 0 .15rem; }
.page-sub { color:#B6C3D3 !important; font-size:.9rem; margin-bottom:1.05rem; }

/* Metrics */
div[data-testid="stMetric"] {
    background:#17263C !important; border:1px solid #334155 !important;
    border-radius:15px; padding:1rem 1.05rem; box-shadow:0 5px 18px #00000020;
}
[data-testid="stMetricLabel"], [data-testid="stMetricLabel"] p {
    color:#B6C3D3 !important; opacity:1 !important; font-weight:600 !important;
}
[data-testid="stMetricValue"], [data-testid="stMetricValue"] div {
    color:#FFFFFF !important; opacity:1 !important;
    font-family:Manrope,sans-serif; font-weight:800 !important;
}

/* Widget labels and controls */
.stApp [data-testid="stWidgetLabel"],
.stApp [data-testid="stWidgetLabel"] *,
.stApp .stSelectbox label, .stApp .stMultiSelect label,
.stApp .stSlider label, .stApp .stNumberInput label,
.stApp .stTextInput label, .stApp .stRadio label,
.stApp .stCheckbox label, .stApp .stDateInput label,
.stApp .stTextArea label {
    color:#E2E8F0 !important; opacity:1 !important; font-weight:600 !important;
}
.stApp input, .stApp textarea {
    color:#FFFFFF !important; background-color:#17263C !important;
    border-color:#475569 !important; opacity:1 !important;
}
.stApp input::placeholder, .stApp textarea::placeholder {
    color:#A8B8CC !important; opacity:1 !important;
}
.stApp [data-baseweb="select"] > div {
    background-color:#17263C !important; color:#FFFFFF !important;
    border-color:#475569 !important;
}
.stApp [data-baseweb="select"] * { color:#FFFFFF !important; opacity:1 !important; }
[data-baseweb="popover"], [data-baseweb="menu"] { background:#17263C !important; }
[data-baseweb="menu"] * { color:#FFFFFF !important; }

/* Tabs: dark surface and high-contrast labels */
.stApp div[data-testid="stTabs"] [data-baseweb="tab-list"] {
    background:#17263C !important; border-bottom:1px solid #475569 !important; gap:8px;
}
.stApp div[data-testid="stTabs"] button[data-baseweb="tab"] {
    background:#17263C !important; color:#FFFFFF !important;
    opacity:1 !important; font-weight:700 !important;
}
.stApp div[data-testid="stTabs"] button[data-baseweb="tab"] * {
    color:#FFFFFF !important; opacity:1 !important;
}
.stApp div[data-testid="stTabs"] button[data-baseweb="tab"][aria-selected="true"],
.stApp div[data-testid="stTabs"] button[data-baseweb="tab"][aria-selected="true"] * {
    background:#203B53 !important; color:#5EEAD4 !important; opacity:1 !important;
}
.stApp div[data-testid="stTabs"] [data-baseweb="tab-highlight"] {
    background:#14B8A6 !important; height:3px !important;
}

/* Charts, tables and buttons */
div[data-testid="stPlotlyChart"], div[data-testid="stDataFrame"] {
    background:#17263C !important; border:1px solid #334155 !important;
    border-radius:15px; padding:.35rem; box-shadow:0 5px 18px #00000020;
}
.stButton button, .stDownloadButton button,
[data-testid="stFormSubmitButton"] button {
    border-radius:10px; font-weight:700; min-height:2.65rem;
    color:#FFFFFF !important; background:#203B53 !important;
    border:1px solid #475569 !important;
}
.stButton button[kind="primary"],
[data-testid="stFormSubmitButton"] button[kind="primary"] {
    background:linear-gradient(100deg,#0D9488,#315BCE) !important;
    border:0 !important;
}

/* Notes and secondary text */
.note { background:#123B3D; border:1px solid #226A67; border-radius:12px; padding:.85rem 1rem; color:#B8F3E8 !important; font-size:.86rem; }
.warning-note { background:#44351C; border:1px solid #80652D; border-radius:12px; padding:.85rem 1rem; color:#FFE4A3 !important; font-size:.86rem; }
.small-muted { color:#B6C3D3 !important; font-size:.78rem; }
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p { color:#B6C3D3 !important; opacity:1 !important; }
hr { border-color:#334155 !important; }

@media(max-width:760px) {
    .block-container { padding:.8rem .7rem 2rem; }
    .hero { padding:1.2rem; border-radius:16px; }
    .hero p { font-size:.86rem; }
    div[data-testid="stHorizontalBlock"] { gap:.55rem; }
}
</style>
""", unsafe_allow_html=True)


# ----------------------------- CHART SETTINGS -----------------------------

PLOT_TEMPLATE = "plotly_dark"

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
            color="#E2E8F0"
        ),
        title=dict(
            font=dict(
                family="Manrope, sans-serif",
                size=16,
                color="#F1F5F9"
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
