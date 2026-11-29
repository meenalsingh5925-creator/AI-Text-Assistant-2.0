import streamlit as st
from transformers import pipeline
import torch

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="AI Text Assistant",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------- CUSTOM DESIGN ----------------

st.markdown("""
<style>

/* ===== GLOBAL THEME ===== */

.stApp {
    background: linear-gradient(135deg, #080D1A 0%, #0D1426 55%, #111A30 100%);
    color: #E8EEFF;
    font-family: 'Inter', sans-serif;
}

/* Main content width */

.block-container {
    max-width: 1400px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

/* ===== SIDEBAR ===== */

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #080E1C 0%, #111B32 100%);
    border-right: 1px solid rgba(255,255,255,0.07);
}

[data-testid="stSidebar"] * {
    color: #E5ECFF;
}

/* ===== HEADINGS ===== */

h1, h2, h3 {
    color: #F4F7FF !important;
    font-weight: 700 !important;
    letter-spacing: -0.5px;
}

p, label, .stMarkdown {
    color: #C4CEE3;
}

/* ===== INPUTS ===== */

.stTextInput input,
.stTextArea textarea,
.stSelectbox div[data-baseweb="select"] {
    background: #111C32 !important;
    color: #F4F7FF !important;
    border: 1px solid #293B5D !important;
    border-radius: 12px !important;
}

.stTextArea textarea:focus,
.stTextInput input:focus {
    border: 1px solid #648BFF !important;
    box-shadow: 0 0 0 2px rgba(79,125,255,0.15) !important;
}

/* ===== BUTTONS ===== */

.stButton > button {
    background: linear-gradient(100deg, #3867F5, #7655E8);
    color: white !important;
    border: none;
    border-radius: 10px;
    padding: 0.65rem 1.3rem;
    font-weight: 600;
    transition: all 0.25s ease;
}

.stButton > button:hover {
    background: linear-gradient(100deg, #527EFF, #916DFF);
    box-shadow: 0 5px 20px rgba(75,105,255,0.25);
    transform: translateY(-2px);
}

/* ===== CARDS ===== */

.ai-card {
    background: linear-gradient(145deg, #15213A, #101A2E);
    border: 1px solid rgba(130,160,220,0.16);
    border-radius: 18px;
    padding: 24px;
    transition: all 0.25s ease;
    box-shadow: 0 8px 25px rgba(0,0,0,0.15);
}

.ai-card:hover {
    border-color: rgba(105,140,255,0.65);
    transform: translateY(-4px);
    box-shadow: 0 12px 30px rgba(30,70,160,0.18);
}

.ai-card h3 {
    color: #FFFFFF !important;
    margin-bottom: 8px;
}

.ai-card p {
    color: #AAB8D3 !important;
    font-size: 14px;
}

/* ===== RESULT PANELS ===== */

.result-box {
    background: #111D33;
    border: 1px solid #2B4168;
    border-radius: 14px;
    padding: 22px;
    color: #EAF0FF;
    margin-top: 15px;
}

/* ===== DIVIDERS ===== */

hr {
    border-color: rgba(255,255,255,0.09) !important;
}

/* ===== METRICS ===== */

[data-testid="stMetric"] {
    background: #15213A;
    border: 1px solid rgba(130,160,220,0.15);
    padding: 18px;
    border-radius: 14px;
}

/* ===== ALERTS ===== */

[data-testid="stAlert"] {
    border-radius: 12px;
}

/* ===== FOOTER ===== */

footer {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)

# ---------------- MODEL LOADING ----------------

@st.cache_resource
def load_models():
    device = 0 if torch.cuda.is_available() else -1

    generator = pipeline(
        "text-generation",
        model="gpt2",
        device=device
    )

    classifier = pipeline(
        "sentiment-analysis",
        model="distilbert/distilbert-base-uncased-finetuned-sst-2-english",
        device=device
    )

    return generator, classifier

# ---------------- SIDEBAR ----------------

def navigate_to(page_name):
    st.session_state.nav_page = page_name

st.sidebar.markdown("# 🤖 AI Assistant")
st.sidebar.caption("Your intelligent writing workspace")

st.sidebar.divider()

if "nav_page" not in st.session_state:
    st.session_state.nav_page = "Home"

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Home",
        "Text Generator",
        "Sentiment Analyzer",
        "Text Summarizer",
        "Text Rewriter"
    ],
    key="nav_page"
)

st.sidebar.divider()
st.sidebar.caption("Powered by Hugging Face Transformers")

# ---------------- HOME PAGE ----------------

if page == "Home":

    # ===== HERO SECTION =====
    st.markdown("""
    <div style="
        background: linear-gradient(120deg, #172B55 0%, #244A91 55%, #5142A6 100%);
        padding: 42px;
        border-radius: 22px;
        border: 1px solid rgba(150,170,255,0.25);
        margin-bottom: 30px;
        box-shadow: 0 12px 35px rgba(30,60,150,0.22);
    ">

        <div style="
            color: #AFC5FF;
            font-size: 13px;
            font-weight: 700;
            letter-spacing: 2px;
            margin-bottom: 16px;
        ">
            YOUR AI-POWERED WORKSPACE
        </div>

        <h1 style="
            color: #FFFFFF !important;
            font-size: 42px !important;
            margin: 0 !important;
            font-weight: 800 !important;
            letter-spacing: -1px;
            line-height: 1.2;
        ">
            Write Smarter with AI.
        </h1>

        <p style="
            color: #D8E2FF !important;
            font-size: 16px;
            margin-top: 16px;
            max-width: 650px;
            line-height: 1.7;
        ">
            Your Ideas. Powered by Intelligence.<br>
            Generate content, analyze sentiment, summarize information
            and rewrite text — all in one intelligent workspace.
        </p>

    </div>
    """, unsafe_allow_html=True)


    # ===== SECTION HEADING =====
    st.markdown("""
    <div style="margin-bottom: 22px;">
        <h2 style="
            color: #F4F7FF;
            font-size: 26px;
            font-weight: 750;
            margin-bottom: 5px;
        ">
            Explore AI Tools
        </h2>
        <p style="
            color: #91A4C5;
            font-size: 14px;
        ">
            Everything you need to create and transform text with AI.
        </p>
    </div>
    """, unsafe_allow_html=True)


    # ===== FIRST ROW =====
    col1, col2 = st.columns(2, gap="large")

    with col1:

        st.markdown("""
        <div class="ai-card">
            <div style="font-size:32px; margin-bottom:14px;">✍️</div>
            <h3>AI Text Generator</h3>
            <p>
                Turn your ideas into engaging content.
                Generate creative paragraphs, stories and text
                using AI-powered language generation.
            </p>
            <div style="
                color:#83A7FF;
                font-size:12px;
                font-weight:600;
                margin-top:18px;
            ">
                AI CONTENT GENERATION
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.button(
            "Open Text Generator →",
            key="home_generator",
            use_container_width=True,
            on_click=navigate_to,
            args=("Text Generator",)
        )

    with col2:

        st.markdown("""
        <div class="ai-card">
            <div style="font-size:32px; margin-bottom:14px;">🧠</div>
            <h3>Sentiment Analyzer</h3>
            <p>
                Understand the emotions behind your text.
                Identify positive and negative sentiment
                through AI-powered text classification.
            </p>
            <div style="
                color:#83A7FF;
                font-size:12px;
                font-weight:600;
                margin-top:18px;
            ">
                NLP & TEXT ANALYSIS
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.button(
            "Open Sentiment Analyzer →",
            key="home_sentiment",
            use_container_width=True,
            on_click=navigate_to,
            args=("Sentiment Analyzer",)
        )


    # ===== SECOND ROW =====
    st.write("")

    col3, col4 = st.columns(2, gap="large")

    with col3:

        st.markdown("""
        <div class="ai-card">
            <div style="font-size:32px; margin-bottom:14px;">📄</div>
            <h3>AI Text Summarizer</h3>
            <p>
                Simplify lengthy information into concise
                and meaningful summaries while preserving
                the important points.
            </p>
            <div style="
                color:#83A7FF;
                font-size:12px;
                font-weight:600;
                margin-top:18px;
            ">
                INTELLIGENT SUMMARIZATION
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.button(
            "Open Text Summarizer →",
            key="home_summarizer",
            use_container_width=True,
            on_click=navigate_to,
            args=("Text Summarizer",)
        )

    with col4:

        st.markdown("""
        <div class="ai-card">
            <div style="font-size:32px; margin-bottom:14px;">✨</div>
            <h3>AI Text Rewriter</h3>
            <p>
                Improve your writing with clearer wording,
                better readability and alternative expressions
                while retaining the original meaning.
            </p>
            <div style="
                color:#83A7FF;
                font-size:12px;
                font-weight:600;
                margin-top:18px;
            ">
                AI WRITING ENHANCEMENT
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.button(
            "Open Text Rewriter →",
            key="home_rewriter",
            use_container_width=True,
            on_click=navigate_to,
            args=("Text Rewriter",)
        )


    # ===== FOOTER =====
    st.write("")
    st.markdown("---")

    st.markdown("""
    <div style="
        text-align:center;
        padding:20px 0 5px 0;
    ">
        <p style="
            color:#8192B1;
            font-size:12px;
            font-weight:600;
            letter-spacing:1px;
        ">
            POWERED BY PYTHON · STREAMLIT · HUGGING FACE
        </p>
        <p style="
            color:#647797;
            font-size:12px;
        ">
            AI Text Assistant | Your Intelligent Writing Workspace
        </p>
    </div>
    """, unsafe_allow_html=True)

# ---------------- TEXT GENERATOR ----------------

elif page == "Text Generator":

    st.markdown("""
    <div class="hero">
        <h1>✍️ AI Text Generator</h1>
        <p>Continue your ideas and generate text using GPT-2.</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### Enter your prompt")

    user_text = st.text_area(
        "Your prompt",
        placeholder="Example: Artificial intelligence is changing the world because...",
        height=180
    )

    max_tokens = st.slider(
        "Maximum new tokens",
        min_value=20,
        max_value=150,
        value=50
    )

    if st.button("✨ Generate Text", type="primary"):

        if not user_text.strip():
            st.warning("Please enter a prompt first.")

        else:
            with st.spinner("GPT-2 is generating your text..."):
                try:
                    generator, _ = load_models()

                    generated = generator(
                        user_text,
                        max_new_tokens=max_tokens,
                        num_return_sequences=1,
                        pad_token_id=generator.tokenizer.eos_token_id,
                        do_sample=True,
                        temperature=0.8
                    )

                    result = generated[0]["generated_text"]

                    st.session_state.generated_result = result

                except Exception as e:
                    st.error(f"Generation failed: {e}")

    if "generated_result" in st.session_state:
        st.markdown("### Generated Result")

        st.markdown(
            f'<div class="section-card">{st.session_state.generated_result}</div>',
            unsafe_allow_html=True
        )

        st.download_button(
            "⬇️ Download Generated Text",
            data=st.session_state.generated_result,
            file_name="generated_text.txt",
            mime="text/plain"
        )


# ---------------- SENTIMENT ANALYZER ----------------

elif page == "Sentiment Analyzer":

    st.markdown("""
    <div class="hero">
        <h1>📊 Sentiment Analyzer</h1>
        <p>Understand the emotional tone of your text using DistilBERT.</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### Enter text for analysis")

    user_text = st.text_area(
        "Your text",
        placeholder="Enter a sentence or paragraph to analyze...",
        height=180
    )

    if st.button("🔍 Analyze Sentiment", type="primary"):

        if not user_text.strip():
            st.warning("Please enter some text first.")

        else:
            with st.spinner("Analyzing sentiment..."):
                try:
                    _, classifier = load_models()

                    sentiment = classifier(user_text)[0]

                    st.session_state.sentiment_result = {
                        "label": sentiment["label"],
                        "score": sentiment["score"]
                    }

                except Exception as e:
                    st.error(f"Analysis failed: {e}")

    if "sentiment_result" in st.session_state:
        result = st.session_state.sentiment_result

        label = result["label"]
        score = result["score"]

        st.markdown("### Analysis Result")

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "Detected Sentiment",
                "😊 POSITIVE" if label == "POSITIVE" else "😞 NEGATIVE"
            )

        with col2:
            st.metric(
                "Confidence Score",
                f"{score * 100:.2f}%"
            )

        st.progress(score)

        if label == "POSITIVE":
            st.success("The model detected a positive sentiment.")
        else:
            st.error("The model detected a negative sentiment.")

        st.caption("Note: The model classifies text as positive or negative; it does not detect every emotion.")

# ---------------- TEXT SUMMARIZER ----------------

elif page == "Text Summarizer":

    st.markdown("""
    <div class="hero">
        <h1>📝 AI Text Summarizer</h1>
        <p>Turn lengthy paragraphs into concise, meaningful summaries.</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### Enter your text")

    input_text = st.text_area(
        "Text to summarize",
        placeholder="Paste an article, notes, or a long paragraph here...",
        height=250
    )

    if st.button("✨ Summarize Text", type="primary"):

        if not input_text.strip():
            st.warning("Please enter some text first.")

        elif len(input_text.split()) < 30:
            st.warning("Please enter at least 30 words for a meaningful summary.")

        else:
            with st.spinner("AI is summarizing your text..."):
                try:
                    _, _, summarizer = load_models()

                    summary = summarizer(
                        input_text,
                        max_length=130,
                        min_length=30,
                        do_sample=False,
                        truncation=True
                    )

                    st.session_state.summary_result = summary[0]["summary_text"]

                except Exception as e:
                    st.error(f"Summarization failed: {e}")

    if "summary_result" in st.session_state:
        st.markdown("### Summary Result")

        st.markdown(
            f'<div class="section-card">{st.session_state.summary_result}</div>',
            unsafe_allow_html=True
        )

        st.download_button(
            "⬇️ Download Summary",
            data=st.session_state.summary_result,
            file_name="text_summary.txt",
            mime="text/plain"
        )


# ---------------- TEXT REWRITER ----------------

elif page == "Text Rewriter":

    st.markdown("""
    <div class="hero">
        <h1>📝 AI Text Rewriter</h1>
        <p>Rewrite your content with improved wording and clarity.</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### Enter your text")

    input_text = st.text_area(
        "Text to rewrite",
        placeholder="Enter the paragraph or sentence you want to rewrite...",
        height=200
    )

    if st.button("✨ Rewrite Text", type="primary"):

        if not input_text.strip():
            st.warning("Please enter some text first.")

        else:
            with st.spinner("AI is rewriting your text..."):
                try:
                    generator, _ = load_models()

                    prompt = (
                        "Rewrite the following text clearly while "
                        "preserving its original meaning:\n\n"
                        + input_text
                        + "\n\nRewritten version:"
                    )

                    rewritten = generator(
                        prompt,
                        max_new_tokens=100,
                        num_return_sequences=1,
                        do_sample=True,
                        temperature=0.7,
                        pad_token_id=generator.tokenizer.eos_token_id
                    )

                    result = rewritten[0]["generated_text"]

                    if result.startswith(prompt):
                        result = result[len(prompt):].strip()

                    st.session_state.rewritten_result = result

                except Exception as e:
                    st.error(f"Rewriting failed: {e}")

    if "rewritten_result" in st.session_state:
        st.markdown("### Rewritten Result")

        st.markdown(
            f'<div class="section-card">{st.session_state.rewritten_result}</div>',
            unsafe_allow_html=True
        )

        st.download_button(
            "⬇️ Download Rewritten Text",
            data=st.session_state.rewritten_result,
            file_name="rewritten_text.txt",
            mime="text/plain"
        )



