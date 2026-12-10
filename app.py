import streamlit as st
import pandas as pd
import joblib

from pathlib import Path
from src.text_preprocessing import clean_text


# =========================================================
# 1. PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="SpamGuard | Email Security",
    page_icon="📧",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =========================================================
# 2. PROJECT PATHS
# =========================================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "spam_classifier.pkl"
VECTORIZER_PATH = BASE_DIR / "models" / "tfidf_vectorizer.pkl"

REPORT_PATH = BASE_DIR / "reports" / "model_performance.csv"

FIGURES_DIR = BASE_DIR / "reports" / "figures"


# =========================================================
# 3. PROFESSIONAL CSS
# =========================================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

:root {
    --primary: #123B63;
    --primary-light: #1D527F;
    --background: #F4F7FB;
    --surface: #FFFFFF;
    --text: #1E293B;
    --muted: #64748B;
    --border: #E2E8F0;
    --success: #059669;
    --danger: #DC2626;
}

/* GLOBAL */

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: var(--background);
    color: var(--text);
}

[data-testid="stAppViewContainer"] {
    background: var(--background);
}

.block-container {
    max-width: 1450px;
    padding: 2.5rem 3rem 3rem 3rem;
}

/* HEADER */

/* SIDEBAR OPEN / CLOSE BUTTON */

[data-testid="stSidebarCollapsedControl"],
[data-testid="stSidebarCollapsedControl"] button,
button[data-testid="stSidebarCollapsedControl"],
[data-testid="stExpandSidebarButton"],
[data-testid="stExpandSidebarButton"] button,
button[data-testid="stExpandSidebarButton"],
[data-testid="collapsedControl"],
[data-testid="collapsedControl"] button,
button[data-testid="collapsedControl"] {
    background-color: #123B63 !important;
    border: 1px solid #123B63 !important;
    border-radius: 9px !important;
    box-shadow: 0 3px 8px rgba(18, 59, 99, 0.20);
    color: #FFFFFF !important;
    opacity: 1 !important;
    filter: none !important;
    visibility: visible !important;
}

[data-testid="stSidebarCollapsedControl"] svg,
[data-testid="stSidebarCollapsedControl"] svg *,
button[data-testid="stSidebarCollapsedControl"] svg,
[data-testid="stExpandSidebarButton"] svg,
[data-testid="stExpandSidebarButton"] svg *,
button[data-testid="stExpandSidebarButton"] svg,
button[data-testid="stExpandSidebarButton"] svg *,
[data-testid="collapsedControl"] svg,
[data-testid="collapsedControl"] svg *,
button[data-testid="collapsedControl"] svg,
[data-testid="stSidebarCollapseButton"] svg,
[data-testid="stSidebarCollapseButton"] svg *,
button[data-testid="stSidebarCollapseButton"] svg,
button[data-testid="stSidebarCollapseButton"] svg *,
button[aria-label*="sidebar" i] svg,
button[aria-label*="sidebar" i] svg * {
    fill: #FF4D4F !important;
    color: #FF4D4F !important;
    stroke: #FF4D4F !important;
    opacity: 1 !important;
}

[data-testid="stSidebarCollapsedControl"]:hover,
[data-testid="stSidebarCollapsedControl"] button:hover,
[data-testid="stExpandSidebarButton"]:hover,
[data-testid="stExpandSidebarButton"] button:hover,
button[data-testid="stExpandSidebarButton"]:hover,
[data-testid="collapsedControl"]:hover,
[data-testid="collapsedControl"] button:hover,
button[data-testid="collapsedControl"]:hover,
button[data-testid="stSidebarCollapsedControl"]:hover {
    background-color: #1D527F !important;
}

[data-testid="stSidebarCollapseButton"],
[data-testid="stSidebarCollapseButton"] button,
button[data-testid="stSidebarCollapseButton"] {
    background-color: #123B63 !important;
    color: #FFFFFF !important;
    border-radius: 7px !important;
    opacity: 1 !important;
}

[data-testid="stSidebarCollapseButton"] svg,
[data-testid="stSidebarCollapseButton"] svg *,
button[data-testid="stSidebarCollapseButton"] svg,
button[data-testid="stSidebarCollapseButton"] svg * {
    color: #FF4D4F !important;
    fill: #FF4D4F !important;
    stroke: #FF4D4F !important;
    opacity: 1 !important;
}

[data-testid="stHeader"] {
    background: var(--background);
}

/* TEXT */

.stMarkdown p,
.stMarkdown li {
    color: #334155;
    line-height: 1.75;
}

.stMarkdown h1,
.stMarkdown h2,
.stMarkdown h3,
.stMarkdown h4 {
    color: var(--primary) !important;
    font-weight: 700;
}

/* SIDEBAR */

[data-testid="stSidebar"] {
    background: #102A43;
    border-right: 1px solid #1E405F;
}

[data-testid="stSidebar"] > div:first-child {
    background: #102A43;
}

[data-testid="stSidebar"] * {
    color: #F8FAFC !important;
}

[data-testid="stSidebar"] button[aria-label*="collapse" i],
[data-testid="stSidebar"] button[title*="collapse" i],
[data-testid="stSidebar"] button[aria-label*="collapse" i] *,
[data-testid="stSidebar"] button[title*="collapse" i] * {
    color: #FF4D4F !important;
    fill: #FF4D4F !important;
    stroke: #FF4D4F !important;
}

[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {
    color: #FFFFFF !important;
}

[data-testid="stSidebar"] hr {
    border-color: #35516C;
    margin: 25px 0;
}

[data-testid="stSidebar"] [role="radiogroup"] {
    gap: 10px;
}

[data-testid="stSidebar"] [role="radiogroup"] label {
    background: transparent;
    border-radius: 8px;
    padding: 9px 12px;
    transition: 0.2s;
}

[data-testid="stSidebar"] [role="radiogroup"] label:hover {
    background: #1E405F;
}

/* PAGE TITLES */

.main-title {
    color: #123B63 !important;
    font-size: 36px;
    font-weight: 800;
    letter-spacing: -1px;
    line-height: 1.3;
    margin-bottom: 8px;
}

.subtitle {
    color: #64748B !important;
    font-size: 15px;
    line-height: 1.7;
    margin-bottom: 30px;
}

.section-title {
    color: #123B63 !important;
    font-size: 23px;
    font-weight: 700;
    margin-top: 25px;
    margin-bottom: 18px;
}

/* DASHBOARD CARDS */

.info-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 14px;
    padding: 23px;
    min-height: 150px;
    box-shadow: 0 4px 15px rgba(15, 42, 67, 0.05);
    transition: all 0.25s ease;
}

.info-card:hover {
    transform: translateY(-4px);
    box-shadow: 0 10px 25px rgba(15, 42, 67, 0.10);
    border-color: #B8CCE0;
}

.card-label {
    color: #64748B !important;
    font-size: 14px;
    font-weight: 600;
}

.card-value {
    color: #123B63 !important;
    font-size: 27px;
    font-weight: 800;
    margin-top: 14px;
    line-height: 1.3;
}

.card-description {
    color: #94A3B8 !important;
    font-size: 12px;
    margin-top: 9px;
    line-height: 1.5;
}

/* BUTTONS */

.stButton > button,
.stFormSubmitButton > button {
    background: #123B63 !important;
    color: #FFFFFF !important;
    border: 1px solid #123B63 !important;
    border-radius: 9px !important;
    padding: 11px 20px !important;
    font-size: 14px;
    font-weight: 600;
    min-height: 44px;
    transition: all 0.2s ease;
}

.stButton > button:hover,
.stFormSubmitButton > button:hover {
    background: #1D527F !important;
    border-color: #1D527F !important;
    box-shadow: 0 5px 12px rgba(18, 59, 99, 0.18);
    transform: translateY(-1px);
}

.stButton > button p,
.stFormSubmitButton > button p {
    color: #FFFFFF !important;
}

/* INPUT FIELDS */

.stTextArea textarea,
.stTextInput input {
    background: #FFFFFF !important;
    color: #1E293B !important;
    border: 1px solid #CBD5E1 !important;
    border-radius: 10px !important;
    font-family: 'Inter', sans-serif;
    font-size: 14px;
}

.stTextArea textarea:focus,
.stTextInput input:focus {
    border-color: #123B63 !important;
    box-shadow: 0 0 0 2px rgba(18, 59, 99, 0.12) !important;
}

.stTextArea textarea::placeholder {
    color: #94A3B8 !important;
}

/* PREDICTION RESULTS */

.result-spam {
    background: #FFF1F0;
    border: 1px solid #FECACA;
    border-left: 5px solid #DC2626;
    border-radius: 12px;
    padding: 25px;
    margin-top: 22px;
}

.result-safe {
    background: #ECFDF5;
    border: 1px solid #A7F3D0;
    border-left: 5px solid #059669;
    border-radius: 12px;
    padding: 25px;
    margin-top: 22px;
}

.result-title {
    font-size: 23px;
    font-weight: 800;
    margin-bottom: 10px;
}

.result-description {
    color: #475569 !important;
    font-size: 14px;
    line-height: 1.7;
}

/* METRICS */

[data-testid="stMetric"] {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 12px;
    padding: 18px;
    box-shadow: 0 3px 10px rgba(15, 42, 67, 0.04);
}

[data-testid="stMetricLabel"] {
    color: #64748B !important;
}

[data-testid="stMetricValue"] {
    color: #123B63 !important;
    font-weight: 800;
}

/* TABLES */

[data-testid="stDataFrame"] {
    border: 1px solid #E2E8F0;
    border-radius: 10px;
    overflow: hidden;
}

/* IMAGES */

[data-testid="stImage"] img {
    border-radius: 10px;
    border: 1px solid #E2E8F0;
}

/* ALERTS */

[data-testid="stAlert"] {
    border-radius: 10px;
}

/* DIVIDERS */

hr {
    border-color: #E2E8F0 !important;
    margin: 25px 0;
}

/* FOOTER */

.footer {
    text-align: center;
    color: #94A3B8 !important;
    font-size: 12px;
    line-height: 1.8;
    padding: 35px 0 15px 0;
    border-top: 1px solid #E2E8F0;
    margin-top: 40px;
}

/* RESPONSIVE */

@media (max-width: 768px) {

    .block-container {
        padding: 1.2rem;
    }

    .main-title {
        font-size: 28px;
    }

    .card-value {
        font-size: 22px;
    }

    .info-card {
        margin-bottom: 12px;
    }

}

</style>
""", unsafe_allow_html=True)


# =========================================================
# 4. LOAD MODEL AND VECTORIZER
# =========================================================

@st.cache_resource
def load_resources():

    if not MODEL_PATH.exists():
        raise FileNotFoundError("Spam classifier model not found.")

    if not VECTORIZER_PATH.exists():
        raise FileNotFoundError("TF-IDF vectorizer not found.")

    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)

    return model, vectorizer


@st.cache_data
def load_performance():

    if REPORT_PATH.exists():
        return pd.read_csv(REPORT_PATH)

    return pd.DataFrame()


try:

    model, vectorizer = load_resources()
    performance_data = load_performance()

except Exception as error:

    st.error(f"Unable to load application resources: {error}")
    st.stop()


# =========================================================
# 5. EMAIL PREDICTION FUNCTION
# =========================================================

def predict_email(email_text):

    if not isinstance(email_text, str) or not email_text.strip():
        return None, "Please enter email content."

    cleaned_email = clean_text(email_text)

    if not cleaned_email:
        return None, "The email does not contain usable text."

    features = vectorizer.transform([cleaned_email])

    prediction = model.predict(features)[0]

    if prediction == 1:
        return "Spam", None

    return "Not Spam", None


# =========================================================
# 6. SIDEBAR NAVIGATION
# =========================================================

with st.sidebar:

    st.markdown(
        """
        <div style="text-align:center; padding:15px 0;">
            <div style="font-size:36px;">✉</div>
            <div style="font-size:25px;font-weight:800;color:white;">
                SpamGuard
            </div>
            <div style="font-size:12px;color:#CBD5E1;">
                Intelligent Email Security
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown("---")

    st.markdown("### Navigation")

    page = st.radio(
        "Navigation",
        [
            "Dashboard",
            "Email Classifier",
            "Model Performance",
            "Visualizations",
            "About Project"
        ],
        label_visibility="collapsed"
    )

    st.markdown("---")

    st.markdown("### Project Information")

    st.write("Machine Learning Project")

    st.write("Algorithm: Linear SVM")

    st.write("Feature Extraction: TF-IDF")

    st.markdown("---")

    st.markdown(
        """
        <div style="font-size:12px;color:#CBD5E1;line-height:2;">
            SpamGuard<br>
            Spam Email Classification System<br>
            Version 1.0
        </div>
        """,
        unsafe_allow_html=True
    )


# =========================================================
# 7. DASHBOARD
# =========================================================

if page == "Dashboard":

    st.markdown(
        '<div class="main-title">Spam Email Classifier</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">An intelligent machine learning '
        'system for identifying spam and legitimate emails.</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-title">Project Overview</div>',
        unsafe_allow_html=True
    )

    st.write(
        "SpamGuard is a machine learning application that analyzes "
        "email content and identifies potentially unwanted messages. "
        "It uses Natural Language Processing, TF-IDF feature extraction "
        "and supervised machine learning."
    )

    st.markdown("<br>", unsafe_allow_html=True)

    if not performance_data.empty:

        best_row = performance_data.iloc[
            performance_data["F1 Score"].idxmax()
        ]

        metrics = [
            (
                "Best Model",
                str(best_row["Model"]),
                "Selected machine learning algorithm"
            ),
            (
                "Accuracy",
                f"{best_row['Accuracy'] * 100:.2f}%",
                "Correct predictions"
            ),
            (
                "Precision",
                f"{best_row['Precision'] * 100:.2f}%",
                "Spam prediction precision"
            ),
            (
                "F1 Score",
                f"{best_row['F1 Score'] * 100:.2f}%",
                "Combined precision and recall"
            )
        ]

        columns = st.columns(4)

        for column, metric in zip(columns, metrics):

            with column:

                st.markdown(
                    f"""
                    <div class="info-card">
                        <div class="card-label">{metric[0]}</div>
                        <div class="card-value">{metric[1]}</div>
                        <div class="card-description">{metric[2]}</div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

    st.markdown("<br>", unsafe_allow_html=True)

    st.markdown(
        '<div class="section-title">How It Works</div>',
        unsafe_allow_html=True
    )

    col1, col2, col3 = st.columns(3)

    with col1:

        st.markdown("### 01. Input Email")

        st.write(
            "Enter or paste the email content into the classifier."
        )

    with col2:

        st.markdown("### 02. Text Processing")

        st.write(
            "The system cleans the text and converts it into "
            "TF-IDF features."
        )

    with col3:

        st.markdown("### 03. Prediction")

        st.write(
            "The trained Linear SVM model predicts the email category."
        )

    st.markdown("<br>", unsafe_allow_html=True)

    st.info(
        "Navigate to Email Classifier to analyze your own email messages."
    )


# =========================================================
# 8. EMAIL CLASSIFIER
# =========================================================

elif page == "Email Classifier":

    st.markdown(
        '<div class="main-title">Email Security Analysis</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Analyze email messages using our '
        'machine learning classification system.</div>',
        unsafe_allow_html=True
    )

    st.markdown("### Enter Email Content")

    st.write(
        "Paste the complete email message below. "
        "The classifier will analyze its content."
    )

    if "email_input" not in st.session_state:
        st.session_state.email_input = ""

    col1, col2 = st.columns(2)

    with col1:

        if st.button("Load Spam Example", use_container_width=True):

            st.session_state.email_input = (
                "Congratulations! You have won a free gift. "
                "Click here to claim your prize immediately. "
                "Limited time offer. Visit our website now."
            )

            st.rerun()

    with col2:

        if st.button("Load Legitimate Example", use_container_width=True):

            st.session_state.email_input = (
                "Hello John, I hope you are doing well. "
                "Please find attached the meeting agenda "
                "for tomorrow's discussion. "
                "Let me know if you have any questions. "
                "Best regards, David."
            )

            st.rerun()

    st.markdown("<br>", unsafe_allow_html=True)

    with st.form("email_prediction_form"):

        email_text = st.text_area(
            "Email Message",
            key="email_input",
            height=230,
            placeholder="Paste your email content here..."
        )

        submitted = st.form_submit_button(
            "Analyze Email",
            use_container_width=True
        )

    if submitted:

        if not email_text.strip():

            st.warning("Please enter an email message.")

        else:

            with st.spinner("Analyzing email content..."):

                prediction, error = predict_email(email_text)

            if error:

                st.error(error)

            elif prediction == "Spam":

                st.markdown(
                    """
                    <div class="result-spam">
                        <div class="result-title" style="color:#B91C1C;">
                            Spam Email Detected
                        </div>
                        <div class="result-description">
                            The machine learning model classified this
                            message as spam. Avoid clicking suspicious
                            links or sharing sensitive information.
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

                st.error("Final Classification: SPAM")

            else:

                st.markdown(
                    """
                    <div class="result-safe">
                        <div class="result-title" style="color:#047857;">
                            Legitimate Email
                        </div>
                        <div class="result-description">
                            The machine learning model classified
                            this message as not spam.
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

                st.success("Final Classification: NOT SPAM")

            st.caption(
                "Note: This prediction is based on learned text patterns. "
                "A legitimate classification does not guarantee that "
                "an email is safe."
            )

    st.markdown("---")

    st.markdown("### How the Classifier Works")

    c1, c2, c3 = st.columns(3)

    with c1:

        st.markdown("**01 — Text Processing**")

        st.write("Cleans and prepares the email message.")

    with c2:

        st.markdown("**02 — Feature Extraction**")

        st.write("Converts text into numerical TF-IDF features.")

    with c3:

        st.markdown("**03 — Classification**")

        st.write("Linear SVM predicts the email category.")


# =========================================================
# 9. MODEL PERFORMANCE
# =========================================================

elif page == "Model Performance":

    st.markdown(
        '<div class="main-title">Model Performance</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Performance comparison of the '
        'machine learning algorithms.</div>',
        unsafe_allow_html=True
    )

    if not performance_data.empty:

        display_data = performance_data.copy()

        for metric in ["Accuracy", "Precision", "Recall", "F1 Score"]:

            display_data[metric] = (
                display_data[metric] * 100
            ).round(2)

        st.markdown("### Model Comparison")

        st.dataframe(
            display_data,
            use_container_width=True,
            hide_index=True
        )

        st.markdown("### Best Model Metrics")

        best_row = performance_data.iloc[
            performance_data["F1 Score"].idxmax()
        ]

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Accuracy",
            f"{best_row['Accuracy'] * 100:.2f}%"
        )

        c2.metric(
            "Precision",
            f"{best_row['Precision'] * 100:.2f}%"
        )

        c3.metric(
            "Recall",
            f"{best_row['Recall'] * 100:.2f}%"
        )

        c4.metric(
            "F1 Score",
            f"{best_row['F1 Score'] * 100:.2f}%"
        )

        st.info(
            f"Selected model: {best_row['Model']}"
        )

    else:

        st.warning("Model performance data is unavailable.")


# =========================================================
# 10. DATA VISUALIZATIONS
# =========================================================

elif page == "Visualizations":

    st.markdown(
        '<div class="main-title">Data Visualizations</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Explore the visual analysis generated '
        'during the machine learning process.</div>',
        unsafe_allow_html=True
    )

    figures = [

        (
            "Email Class Distribution",
            "class_distribution.png",
            "Distribution of spam and legitimate emails."
        ),

        (
            "Email Length Distribution",
            "email_length_distribution.png",
            "Comparison of email lengths across categories."
        ),

        (
            "Spam Word Frequency",
            "word_frequency_spam.png",
            "Most frequent words found in spam emails."
        ),

        (
            "Legitimate Email Word Frequency",
            "word_frequency_not_spam.png",
            "Most frequent words found in legitimate emails."
        ),

        (
            "Spam Word Cloud",
            "wordcloud_spam.png",
            "Common words appearing in spam messages."
        ),

        (
            "Legitimate Email Word Cloud",
            "wordcloud_not_spam.png",
            "Common words appearing in legitimate messages."
        ),

        (
            "Confusion Matrix",
            "confusion_matrix.png",
            "Comparison between actual and predicted classifications."
        ),

        (
            "Model Comparison",
            "model_comparison.png",
            "Comparison of machine learning model metrics."
        )

    ]

    for index in range(0, len(figures), 2):

        col1, col2 = st.columns(2)

        for column, figure in zip(
            [col1, col2],
            figures[index:index + 2]
        ):

            title, filename, description = figure

            image_path = FIGURES_DIR / filename

            with column:

                st.markdown(f"### {title}")

                if image_path.exists():

                    st.image(
                        str(image_path),
                        use_container_width=True
                    )

                    st.caption(description)

                else:

                    st.warning(
                        f"Visualization not found: {filename}"
                    )


# =========================================================
# 11. ABOUT PROJECT
# =========================================================

elif page == "About Project":

    st.markdown(
        '<div class="main-title">About the Project</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Understanding the technology '
        'behind SpamGuard.</div>',
        unsafe_allow_html=True
    )

    st.markdown("### Project Description")

    st.write(
        "Spam Email Classifier is a machine learning project "
        "developed to distinguish unwanted spam emails from "
        "legitimate email messages. It uses text preprocessing, "
        "TF-IDF feature extraction and supervised learning."
    )

    st.markdown("### Technologies Used")

    technologies = {

        "Programming Language": "Python",

        "Data Processing": "Pandas, NumPy",

        "Machine Learning": "Scikit-learn",

        "Natural Language Processing": "NLTK and Text Processing",

        "Feature Extraction": "TF-IDF Vectorizer",

        "Data Visualization": "Matplotlib, Seaborn, WordCloud",

        "Web Application": "Streamlit"

    }

    tech_df = pd.DataFrame(
        list(technologies.items()),
        columns=["Category", "Technology"]
    )

    st.dataframe(
        tech_df,
        use_container_width=True,
        hide_index=True
    )

    st.markdown("### Machine Learning Algorithms")

    algorithms = [

        "Multinomial Naive Bayes",

        "Logistic Regression",

        "Random Forest",

        "Linear Support Vector Machine"

    ]

    for algorithm in algorithms:

        st.write(f"• {algorithm}")

    st.markdown("### Project Workflow")

    workflow = [

        "Dataset Collection",

        "Data Exploration",

        "Text Preprocessing",

        "Exploratory Data Analysis",

        "TF-IDF Feature Extraction",

        "Model Training",

        "Model Evaluation",

        "Email Classification"

    ]

    for index, step in enumerate(workflow, start=1):

        st.write(f"{index}. {step}")

    st.markdown("### Disclaimer")

    st.info(
        "This project provides automated email classification "
        "based on learned text patterns. It should not be used "
        "as the only method for determining email safety."
    )


# =========================================================
# 12. FOOTER
# =========================================================

st.markdown(
    """
    <div class="footer">
        <strong>SpamGuard</strong> | Spam Email Classification System
        <br>
        Developed using Python, Machine Learning and Streamlit
        <br>
        Version 1.0
    </div>
    """,
    unsafe_allow_html=True
)