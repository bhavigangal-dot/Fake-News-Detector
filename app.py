import streamlit as st
import pickle
import re

st.set_page_config(
    page_title="Fake News Detector",
    page_icon="📰",
    layout="centered"
)

# DESIGN
st.markdown("""
<style>
    .stApp {
        background-color: #fffafa;
    }

    /* Remove the black Streamlit top bar */
    header[data-testid="stHeader"] {
        display: none;
    }

    div[data-testid="stToolbar"] {
        display: none;
    }

    div[data-testid="stDecoration"] {
        display: none;
    }

    .block-container {
        max-width: 850px;
        padding-top: 2rem;
        padding-bottom: 2rem;
    }

    /* Main heading */
    .header {
        background: white;
        padding: 30px;
        border-radius: 12px;
        border: 1px solid #f0dfe2;
        border-top: 5px solid #a51d35;
        margin-bottom: 32px;
    }

    .eyebrow {
        color: #a51d35;
        font-size: 12px;
        font-weight: 700;
        letter-spacing: 2px;div
        margin-bottom: 12px;
    }

    .header h1 {
        color: #222222 !important;
        font-size: 36px;
        font-weight: 750;
        margin: 0;
    }
    /* Keep all main headings black */
    .section-heading,
    h2, h3, h4,
    div[data-testid="stMarkdownContainer"] h1,
    div[data-testid="stMarkdownContainer"] h2,
    div[data-testid="stMarkdownContainer"] h3,
    div[data-testid="stMarkdownContainer"] h4 {
    color: #222222 !important;
    opacity: 1 !important;
}

    .header p {
        color: #666666;
        font-size: 15px;
        margin-top: 10px;
        margin-bottom: 0;
    }

    .section-heading {
        color: #303030;
        font-size: 22px;
        font-weight: 700;
        margin-bottom: 5px;
    }

    .section-description {
        color: #777777;
        font-size: 14px;
        margin-bottom: 22px;
    }

    label {
        color: #333333 !important;
        font-weight: 600 !important;
    }

    /* Input fields */
    /* Make entered text black and clearly visible */
    div[data-testid="stTextInput"] input,
    div[data-testid="stTextArea"] textarea {
    background: white !important;
    color: #222222 !important;
    -webkit-text-fill-color: #222222 !important;
    border: 1px solid #dfcfd2;
    border-radius: 8px;
    font-size: 15px;
}

    /* Make placeholder text darker too */
    div[data-testid="stTextInput"] input::placeholder,
    div[data-testid="stTextArea"] textarea::placeholder {
    color: #555555 !important;
    opacity: 1 !important;
}

    div[data-testid="stTextInput"] input:focus,
    div[data-testid="stTextArea"] textarea:focus {
        border-color: #a51d35;
        box-shadow: 0 0 0 1px #a51d35;
    }

    div[data-testid="stTextInput"] input::placeholder,
    div[data-testid="stTextArea"] textarea::placeholder {
        color: #999999;
        opacity: 1;
    }

    /* Analyse button */
    div.stButton > button {
        background-color: #a51d35;
        color: white;
        border: 1px solid #a51d35;
        border-radius: 8px;
        min-height: 48px;
        font-size: 15px;
        font-weight: 650;
    }

    div.stButton > button:hover {
        background-color: #86162b;
        border-color: #86162b;
        color: white;
    }

    /* Result panels */
    .result {
        padding: 20px;
        border-radius: 9px;
        margin-top: 12px;
        font-size: 19px;
        font-weight: 700;
    }

    .fake {
        background: #fff0f1;
        border: 1px solid #efc3c9;
        color: #a51d35;
    }

    .real {
        background: #edf7f1;
        border: 1px solid #c8e4d2;
        color: #28734b;
    }

    .result-description {
        font-size: 14px;
        font-weight: 400;
        margin-top: 7px;
        color: #555555;
    }

    .disclaimer {
        background: white;
        border: 1px solid #f0dfe2;
        border-left: 4px solid #a51d35;
        border-radius: 7px;
        padding: 16px;
        color: #666666;
        font-size: 13px;
        line-height: 1.6;
    }

    .footer {
        text-align: center;
        color: #999999;
        font-size: 12px;
        margin-top: 30px;
    }

    hr {
        border-color: #eeeeee;
    }
</style>
""", unsafe_allow_html=True)


# LOAD MODEL
@st.cache_resource
def load_model():
    with open("fake_news_model.pkl", "rb") as file:
        model = pickle.load(file)

    with open("tfidf_vectorizer.pkl", "rb") as file:
        tfidf = pickle.load(file)

    return model, tfidf


model, tfidf = load_model()


# TEXT CLEANING
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'<.*?>', '', text)
    text = re.sub(r'http\S+|www\S+', '', text)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


# HEADER
st.markdown("""
<div class="header">
    <div class="eyebrow">MACHINE LEARNING PROJECT</div>
    <h1>Fake News Detector</h1>
    <p>Fake News Detection System</p>
    <p>Analyse news articles using machine learning.</p>
</div>
""", unsafe_allow_html=True)


# INPUT SECTION
st.markdown(
    '<div class="section-heading">Check a news article</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="section-description">Enter the headline and article below to get a prediction.</div>',
    unsafe_allow_html=True
)

title = st.text_input(
    "News Headline",
    placeholder="Enter the news headline here..."
)

article = st.text_area(
    "News Article",
    placeholder="Paste the complete news article here...",
    height=220
)


# PREDICTION
if st.button("Analyse News", use_container_width=True):

    if not title.strip() or not article.strip():
        st.warning("Please enter both the headline and article.")

    else:
        content = clean_text(title) + " " + clean_text(article)

        if not content.strip():
            st.warning("Please enter valid news content.")

        else:
            transformed_text = tfidf.transform([content])
            prediction = model.predict(transformed_text)[0]

            st.divider()
            st.markdown("### Analysis Result")

            if prediction == 0:
                st.markdown("""
                <div class="result fake">
                    ⚠ FAKE NEWS
                    <div class="result-description">
                        The model has classified this article as potentially fake.
                    </div>
                </div>
                """, unsafe_allow_html=True)

            else:
                st.markdown("""
                <div class="result real">
                    ✓ REAL NEWS
                    <div class="result-description">
                        The model has classified this article as potentially real.
                    </div>
                </div>
                """, unsafe_allow_html=True)


# DISCLAIMER
st.divider()
st.markdown("#### Disclaimer")

st.markdown("""
<div class="disclaimer">
    This application uses machine learning to classify news articles.
    Predictions may be incorrect and do not confirm whether a story is
    factually true. Always verify important information through reliable
    sources and independent fact-checking.
</div>
""", unsafe_allow_html=True)


# FOOTER
st.markdown("""
<div class="footer">
    Fake News Detector | Built with Python and Streamlit
</div>
""", unsafe_allow_html=True)
