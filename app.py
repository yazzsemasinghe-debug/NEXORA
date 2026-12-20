from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report


# ================= CONFIGURATION =================

BASE_DIR = Path(__file__).parent
DATA_PATH = BASE_DIR / "data" / "sample_tickets.csv"

st.set_page_config(
    page_title="NEXORA | IT Intelligence",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ================= CUSTOM CSS =================

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background: radial-gradient(
        ellipse at 10% 0%,
        #14233e 0%,
        #0a1020 42%,
        #080d18 100%
    );
    color: #edf3ff;
}

[data-testid="stSidebar"] {
    background: #0b1425;
    border-right: 1px solid #1c2c46;
}

[data-testid="stSidebar"] * {
    color: #dce8fb;
}

h1, h2, h3 {
    font-family: 'Space Grotesk', sans-serif !important;
    color: #f4f7ff !important;
}

.hero {
    padding: 24px 28px;
    border: 1px solid #263b5c;
    border-radius: 18px;
    background: linear-gradient(
        115deg,
        rgba(24,49,83,.96),
        rgba(16,28,49,.92)
    );
    margin-bottom: 22px;
    box-shadow: 0 12px 36px rgba(0,0,0,.18);
}

.eyebrow {
    color: #62d9f5;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 2px;
    text-transform: uppercase;
}

.hero-title {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 36px;
    font-weight: 700;
    margin: 7px 0 3px;
    color: #fff;
}

.hero-sub {
    color: #aabbd4;
    font-size: 14px;
}

.kpi {
    background: linear-gradient(145deg,#14243d,#101b2e);
    border: 1px solid #263b5b;
    border-radius: 15px;
    padding: 17px 18px;
    min-height: 112px;
}

.kpi-label {
    color: #9db0ca;
    font-size: 12px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: .7px;
}

.kpi-value {
    font-family: 'Space Grotesk',sans-serif;
    color: #f4f8ff;
    font-size: 29px;
    font-weight: 700;
    margin-top: 7px;
}

.kpi-note {
    font-size: 11px;
    color: #67d8ee;
    margin-top: 2px;
}

.section-label {
    color: #67d8ee;
    font-size: 11px;
    letter-spacing: 1.6px;
    text-transform: uppercase;
    font-weight: 700;
    margin: 8px 0 12px;
}

.insight {
    background: #11243a;
    border: 1px solid #234263;
    border-left: 3px solid #4ccce8;
    padding: 13px 15px;
    border-radius: 10px;
    margin: 8px 0;
    color: #dce9fa;
    font-size: 13px;
}

div[data-testid="stMetric"] {
    background: #14243d;
    border: 1px solid #263b5b;
    padding: 14px 16px;
    border-radius: 14px;
}

div[data-testid="stMetricLabel"] {
    color: #a9bbd2;
}

div[data-testid="stMetricValue"] {
    color: #f4f8ff;
}

.stButton>button,
.stDownloadButton>button {
    border-radius: 9px;
    border: 1px solid #3d7194;
    background: #153858;
    color: #f4fbff;
    font-weight: 600;
}

.stButton>button:hover,
.stDownloadButton>button:hover {
    border-color: #5ad9f2;
    color: white;
    background: #1b4b70;
}

[data-testid="stDataFrame"] {
    border: 1px solid #263b5b;
    border-radius: 12px;
}

</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ================= DATA CONFIGURATION =================

REQUIRED_COLUMNS = [
    "ticket_id",
    "created_date",
    "department",
    "description",
    "category",
    "priority",
    "status",
    "resolution_hours",
    "technician"
]

COLUMN_DESCRIPTIONS = [
    "Unique ticket identifier",
    "Ticket creation date",
    "Team or department",
    "Free-text issue description",
    "Labeled issue category",
    "Low / Medium / High / Critical",
    "Open / In Progress / Pending / Resolved",
    "Resolution duration in hours",
    "Assigned technician"
]


# ================= DATA CLEANING =================

def load_data(uploaded_file=None):

    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
    else:
        df = pd.read_csv(DATA_PATH)

    df.columns = [
        str(c).strip().lower().replace(" ", "_")
        for c in df.columns
    ]

    missing = [
        c for c in REQUIRED_COLUMNS
        if c not in df.columns
    ]

    if missing:
        raise ValueError(
            "Missing required columns: " + ", ".join(missing)
        )

    df["created_date"] = pd.to_datetime(
        df["created_date"], errors="coerce"
    )

    df["resolution_hours"] = pd.to_numeric(
        df["resolution_hours"], errors="coerce"
    )

    for col in [
        "department", "description", "category",
        "priority", "status", "technician"
    ]:
        df[col] = (
            df[col].fillna("Unknown")
            .astype(str).str.strip()
        )

    df["priority"] = df["priority"].str.title()
    df["status"] = df["status"].str.title()
    df["category"] = df["category"].str.title()

    df = df.dropna(
        subset=["created_date", "description"]
    )

    return df


# ================= MACHINE LEARNING =================

def build_model(df):

    training = df.dropna(
        subset=["description", "category"]
    ).copy()

    training = training[
        training["category"].str.lower() != "unknown"
    ]

    if (
        training["category"].nunique() < 2
        or len(training) < 8
    ):
        return None, None, None

    counts = training["category"].value_counts()

    stratify = (
        training["category"]
        if counts.min() >= 2 else None
    )

    model = Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                ngram_range=(1, 2),
                stop_words="english",
                max_features=5000,
                sublinear_tf=True
            )
        ),
        (
            "classifier",
            LogisticRegression(
                max_iter=1000,
                class_weight="balanced"
            )
        )
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        training["description"],
        training["category"],
        test_size=0.25,
        random_state=42,
        stratify=stratify
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    score = accuracy_score(y_test, predictions)

    report = classification_report(
        y_test,
        predictions,
        zero_division=0,
        output_dict=True
    )

    return model, score, report


# ================= UI COMPONENTS =================

def kpi(label, value, note):

    st.markdown(
        f"""
        <div class="kpi">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-note">{note}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


def style_chart(fig):

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(
            family="DM Sans",
            color="#dce8fb"
        ),
        margin=dict(l=10, r=10, t=35, b=10),
        legend_title_text=""
    )

    fig.update_xaxes(
        gridcolor="rgba(130,160,195,.12)"
    )

    fig.update_yaxes(
        gridcolor="rgba(130,160,195,.12)"
    )

    return fig


# ================= SIDEBAR =================

with st.sidebar:

    st.markdown("# ✦ NEXORA")
    st.caption("IT SUPPORT INTELLIGENCE")
    st.markdown("---")

    page = st.radio(
        "NAVIGATION",
        [
            "Overview",
            "Ticket Explorer",
            "AI Analyzer",
            "Data & Guide"
        ]
    )

    st.markdown("---")

    uploaded = st.file_uploader(
        "Upload ticket CSV",
        type=["csv"],
        help="Use the sample CSV format shown in Data & Guide."
    )

    st.caption("200MB per file · CSV")
    st.markdown("---")
    st.caption("NEXORA · Portfolio Edition")


# ================= LOAD DATA =================

try:
    df = load_data(uploaded)

except Exception as exc:
    st.error(f"Could not load dataset: {exc}")
    st.stop()

model, model_score, model_report = build_model(df)


# ================= HERO =================

st.markdown(
    """
    <div class="hero">
        <div class="eyebrow">
            IT OPERATIONS · INTELLIGENCE CENTER
        </div>
        <div class="hero-title">NEXORA</div>
        <div class="hero-sub">
            Turn support incidents into actionable IT insights.
        </div>
    </div>
    """,
    unsafe_allow_html=True
)


# =====================================================
# PAGE 1 - OVERVIEW
# =====================================================

if page == "Overview":

    st.markdown(
        '<div class="section-label">Operational snapshot</div>',
        unsafe_allow_html=True
    )

    total = len(df)

    open_count = int(
        df["status"].str.lower().isin(
            ["open", "in progress", "pending"]
        ).sum()
    )

    resolved = int(
        df["status"].str.lower().eq("resolved").sum()
    )

    avg_hours = df.loc[
        df["resolution_hours"].notna(),
        "resolution_hours"
    ].mean()

    critical = int(
        df["priority"].str.lower().eq("critical").sum()
    )

    c = st.columns(5)

    with c[0]:
        kpi("Total tickets", f"{total:,}", "Records analyzed")

    with c[1]:
        kpi("Open / active", f"{open_count:,}", "Needs attention")

    with c[2]:
        kpi("Resolved", f"{resolved:,}", "Marked resolved")

    with c[3]:
        kpi("Critical", f"{critical:,}", "Highest priority")

    with c[4]:
        value = (
            f"{avg_hours:.1f}h"
            if pd.notna(avg_hours) else "N/A"
        )
        kpi("Avg. resolution", value, "Among known values")

    st.markdown("<br>", unsafe_allow_html=True)

    left, right = st.columns(2)

    with left:

        st.markdown(
            '<div class="section-label">Tickets by issue category</div>',
            unsafe_allow_html=True
        )

        cat = (
            df["category"].value_counts()
            .rename_axis("Category")
            .reset_index(name="Tickets")
        )

        fig = px.bar(
            cat,
            x="Category",
            y="Tickets",
            color="Category",
            text="Tickets"
        )

        fig.update_layout(showlegend=False)

        st.plotly_chart(
            style_chart(fig),
            width="stretch"
        )

    with right:

        st.markdown(
            '<div class="section-label">Priority distribution</div>',
            unsafe_allow_html=True
        )

        pr = (
            df["priority"].value_counts()
            .rename_axis("Priority")
            .reset_index(name="Tickets")
        )

        fig = px.pie(
            pr,
            names="Priority",
            values="Tickets",
            hole=0.62
        )

        st.plotly_chart(
            style_chart(fig),
            width="stretch"
        )

    left, right = st.columns(2)

    with left:

        st.markdown(
            '<div class="section-label">Incident trend</div>',
            unsafe_allow_html=True
        )

        trend = (
            df.assign(
                Month=df["created_date"]
                .dt.to_period("M").astype(str)
            )
            .groupby("Month")
            .size()
            .reset_index(name="Tickets")
        )

        fig = px.line(
            trend,
            x="Month",
            y="Tickets",
            markers=True
        )

        fig.update_traces(
            line=dict(width=3, color="#56d5ed"),
            marker=dict(size=7)
        )

        st.plotly_chart(
            style_chart(fig),
            width="stretch"
        )

    with right:

        st.markdown(
            '<div class="section-label">Average resolution by category</div>',
            unsafe_allow_html=True
        )

        res = (
            df.groupby("category", as_index=False)
            ["resolution_hours"].mean()
            .dropna()
        )

        fig = px.bar(
            res,
            x="category",
            y="resolution_hours",
            color="category"
        )

        fig.update_layout(
            showlegend=False,
            yaxis_title="Hours"
        )

        st.plotly_chart(
            style_chart(fig),
            width="stretch"
        )

    st.markdown(
        '<div class="section-label">Automated operational insights</div>',
        unsafe_allow_html=True
    )

    top_cat = df["category"].value_counts()
    top_priority = df["priority"].value_counts()

    if len(top_cat):

        st.markdown(
            f"""
            <div class="insight">
            ✦ <b>{top_cat.index[0]}</b> is the most frequent
            issue category, accounting for
            {top_cat.iloc[0]} of {total} tickets
            ({top_cat.iloc[0]/total:.0%}).
            </div>
            """,
            unsafe_allow_html=True
        )

    if len(top_priority):

        st.markdown(
            f"""
            <div class="insight">
            ✦ <b>{top_priority.index[0]}</b> is the most
            common priority level.
            </div>
            """,
            unsafe_allow_html=True
        )

    if critical:

        st.markdown(
            f"""
            <div class="insight">
            ⚑ There are <b>{critical}</b> critical tickets.
            Review these before lower-priority incidents.
            </div>
            """,
            unsafe_allow_html=True
        )


# =====================================================
# PAGE 2 - TICKET EXPLORER
# =====================================================

elif page == "Ticket Explorer":

    st.markdown("## Ticket Explorer")
    st.caption("Filter, inspect and export support incidents.")

    f1, f2, f3 = st.columns(3)

    with f1:
        categories = st.multiselect(
            "Category",
            sorted(df["category"].unique()),
            default=sorted(df["category"].unique())
        )

    with f2:
        priorities = st.multiselect(
            "Priority",
            sorted(df["priority"].unique()),
            default=sorted(df["priority"].unique())
        )

    with f3:
        statuses = st.multiselect(
            "Status",
            sorted(df["status"].unique()),
            default=sorted(df["status"].unique())
        )

    filtered = df[
        df["category"].isin(categories)
        & df["priority"].isin(priorities)
        & df["status"].isin(statuses)
    ]

    st.write(
        f"Showing **{len(filtered):,}** of **{len(df):,}** tickets"
    )

    filtered = filtered.sort_values(
        "created_date",
        ascending=False
    )

    st.dataframe(
        filtered,
        width="stretch",
        hide_index=True
    )

    st.download_button(
        "Download filtered tickets CSV",
        filtered.to_csv(index=False).encode("utf-8"),
        "nexora_filtered_tickets.csv",
        "text/csv"
    )


# =====================================================
# PAGE 3 - AI ANALYZER
# =====================================================

elif page == "AI Analyzer":

    st.markdown("## AI Incident Analyzer")

    st.caption(
        "A machine-learning model learns issue categories "
        "from labeled ticket descriptions."
    )

    if model is None:

        st.warning(
            "Not enough labeled examples to train a classifier. "
            "Upload a larger dataset with at least two categories."
        )

    else:

        a, b = st.columns(2)

        with a:
            st.metric(
                "Validation accuracy",
                f"{model_score:.1%}"
            )

        with b:
            st.metric(
                "Training records",
                f"{len(df):,}"
            )

        st.caption(
            "Accuracy is measured on a held-out sample. "
            "It is not a guarantee of real-world performance."
        )

        st.markdown("---")
        st.markdown("### Classify a new IT issue")

        issue = st.text_area(
            "Describe the technical issue",
            placeholder=(
                "Example: I cannot connect to the office Wi-Fi "
                "and the network icon shows no internet access."
            ),
            height=130
        )

        if st.button(
            "Analyze issue",
            type="primary",
            disabled=not issue.strip()
        ):

            prediction = model.predict([issue])[0]

            probabilities = model.predict_proba([issue])[0]

            classes = model.named_steps[
                "classifier"
            ].classes_

            confidence = float(np.max(probabilities))

            st.success(
                f"Predicted category: {prediction}"
            )

            st.progress(
                confidence,
                text=f"Model confidence: {confidence:.1%}"
            )

            probability_data = pd.DataFrame({
                "Category": classes,
                "Probability": probabilities
            }).sort_values(
                "Probability",
                ascending=False
            )

            st.markdown("#### Category probability breakdown")

            fig = px.bar(
                probability_data,
                x="Category",
                y="Probability",
                color="Category"
            )

            fig.update_layout(showlegend=False)

            st.plotly_chart(
                style_chart(fig),
                width="stretch"
            )

            st.info(
                "This is a model prediction, not a confirmed "
                "diagnosis. A technician should review the issue."
            )

            if confidence < 0.45:
                st.warning(
                    "Confidence is low. Collect more details "
                    "or review the category manually."
                )

        # EXPANDABLE MODEL EXPLANATION

        st.markdown("---")
        st.markdown("### Model details")

        with st.expander(
            "Explore how the AI model works",
            expanded=True
        ):

            st.markdown("#### Algorithm")

            st.write(
                "NEXORA uses a supervised machine-learning "
                "pipeline combining TF-IDF text features "
                "and Logistic Regression."
            )

            st.markdown("#### 1. TF-IDF Vectorization")

            st.write(
                "TF-IDF converts written ticket descriptions "
                "into numerical features. Important words "
                "receive higher weights than common words."
            )

            st.markdown("#### 2. Logistic Regression")

            st.write(
                "Logistic Regression learns patterns between "
                "the numerical text features and known issue "
                "categories. It predicts the probability of "
                "each category for a new ticket."
            )

            st.markdown("#### 3. Training process")

            st.write(
                "The dataset is divided into training and "
                "testing subsets. The model learns from the "
                "training records and is evaluated using "
                "unseen testing records."
            )

            st.markdown("#### 4. Model configuration")

            st.code(
                """
TfidfVectorizer(
    ngram_range=(1, 2),
    stop_words="english",
    max_features=5000
)

LogisticRegression(
    max_iter=1000,
    class_weight="balanced"
)
                """,
                language="python"
            )

            st.markdown("#### 5. Model evaluation")

            st.write(
                f"Validation accuracy: {model_score:.1%}"
            )

            if model_report is not None:

                report_df = pd.DataFrame(
                    model_report
                ).transpose()

                st.dataframe(
                    report_df.round(3),
                    width="stretch"
                )

            st.markdown("#### 6. Limitations")

            st.write(
                "Performance depends on dataset size, quality, "
                "category balance and consistency. The model may "
                "make incorrect predictions for unfamiliar issues. "
                "A human technician should always review results."
            )


# =====================================================
# PAGE 4 - DATA & GUIDE
# =====================================================

elif page == "Data & Guide":

    st.markdown("## Data & Project Guide")

    st.write(
        "NEXORA analyzes IT support ticket records. "
        "Upload a CSV in the sidebar or use the sample dataset."
    )

    st.markdown("### Required CSV columns")

    schema = pd.DataFrame({
        "Column": REQUIRED_COLUMNS,
        "Description": COLUMN_DESCRIPTIONS
    })

    st.dataframe(
        schema,
        width="stretch",
        hide_index=True
    )

    st.download_button(
        "Download sample dataset",
        df.to_csv(index=False).encode("utf-8"),
        "nexora_sample_tickets.csv",
        "text/csv"
    )

    st.markdown("---")
    st.markdown("### About this project")

    st.write(
        "NEXORA is an AI-powered IT Support Intelligence "
        "dashboard. It demonstrates data cleaning, exploratory "
        "data analysis, interactive visualization and supervised "
        "text classification for IT support incidents."
    )

    st.markdown("### Technologies used")

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        st.info("Python")

    with c2:
        st.info("Streamlit")

    with c3:
        st.info("Pandas")

    with c4:
        st.info("Scikit-learn")

    st.warning(
        "The included sample records are synthetic demonstration "
        "data, not records from a real company. Do not upload "
        "confidential employee, customer or company data."
    )

    st.markdown("### Recommended next improvements")

    improvements = [
        "Add authentication and user roles.",
        "Connect a real ticketing database.",
        "Collect a larger, permissioned dataset.",
        "Evaluate the model with precision, recall and F1-score.",
        "Add technician workflow and audit logging."
    ]

    for i, item in enumerate(improvements, start=1):
        st.write(f"{i}. {item}")


# ================= FOOTER =================

st.markdown(
    """
    <div style="text-align:center; padding:20px; color:#A7B0C0;">
        NEXORA · AI-Powered IT Support Analytics · Built with Python, Streamlit, Pandas and Scikit-learn
        <br><br>
        <span style="color:#67D8F5;">
            Developed by Karunarathne S.M.N.A.
        </span>
    </div>
    """,
    unsafe_allow_html=True
)