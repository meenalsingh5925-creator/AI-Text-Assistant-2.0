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
    st.markdown("## Explore AI Tools")

    st.markdown("""
    <p style="color:#91A4C5; font-size:14px;">
        Everything you need to create and transform text with AI.
    </p>
    """, unsafe_allow_html=True)

    st.write("")

    # ===== FIRST ROW =====
    col1, col2 = st.columns(2, gap="large")

    with col1:
        st.markdown("""
        <div class="ai-card">
            <div style="font-size:32px; margin-bottom:14px;">✍️</div>
            <h3>AI Text Generator</h3>
            <p>Create engaging content, creative ideas and paragraphs using AI-powered text generation.</p>
            <div style="color:#83A7FF; font-size:12px; font-weight:600; margin-top:18px;">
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
            <p>Discover whether your text expresses positive or negative sentiment using AI.</p>
            <div style="color:#83A7FF; font-size:12px; font-weight:600; margin-top:18px;">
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

    st.write("")

    # ===== SECOND ROW =====
    col3, col4 = st.columns(2, gap="large")

    with col3:
        st.markdown("""
        <div class="ai-card">
            <div style="font-size:32px; margin-bottom:14px;">📄</div>
            <h3>AI Text Summarizer</h3>
            <p>Convert lengthy information into concise, meaningful and easy-to-read summaries.</p>
            <div style="color:#83A7FF; font-size:12px; font-weight:600; margin-top:18px;">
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
            <p>Improve your writing with clearer wording while preserving its original meaning.</p>
            <div style="color:#83A7FF; font-size:12px; font-weight:600; margin-top:18px;">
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
    <div style="text-align:center; padding:20px 0 5px 0;">
        <p style="color:#8192B1; font-size:12px; font-weight:600; letter-spacing:1px;">
            POWERED BY PYTHON · STREAMLIT · HUGGING FACE
        </p>
        <p style="color:#647797; font-size:12px;">
            AI Text Assistant | Your Intelligent Writing Workspace
        </p>
    </div>
    """, unsafe_allow_html=True)

# ---------------- TEXT GENERATOR ----------------

elif page == "Text Generator":

    # ===== HERO SECTION =====
    st.markdown("""
    <div style="
        background: linear-gradient(120deg, #172B55 0%, #244A91 55%, #5142A6 100%);
        padding: 35px;
        border-radius: 20px;
        border: 1px solid rgba(150,170,255,0.25);
        margin-bottom: 28px;
        box-shadow: 0 12px 35px rgba(30,60,150,0.18);
    ">
        <div style="color:#AFC5FF; font-size:12px;
                    font-weight:700; letter-spacing:2px;">
            AI CONTENT GENERATION
        </div>
        <h1 style="color:white !important; font-size:36px !important;
                   margin:12px 0 !important;">
            ✍️ AI Text Generator
        </h1>
        <p style="color:#D8E2FF; font-size:15px; line-height:1.7;">
            Turn your ideas into meaningful content.
            Enter a prompt and let GPT-2 continue writing for you.
        </p>
    </div>
    """, unsafe_allow_html=True)

    # ===== INPUT SECTION =====
    st.markdown("### Your Writing Prompt")
    st.caption("Give the AI a starting point. Be as descriptive as you like.")

    user_text = st.text_area(
        "Your prompt",
        placeholder="Example: Artificial intelligence is changing the world because...",
        height=180,
        label_visibility="collapsed"
    )

    st.write("")

    # ===== SETTINGS =====
    st.markdown("### Generation Settings")

    max_tokens = st.slider(
        "Maximum new tokens",
        min_value=20,
        max_value=150,
        value=50,
        help="Controls how much additional text GPT-2 generates."
    )

    st.caption(f"Maximum output length: {max_tokens} new tokens")

    st.write("")

    # ===== GENERATE BUTTON =====
    if st.button("✨ Generate Text", type="primary", use_container_width=True):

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

    # ===== GENERATED RESULT =====
    if "generated_result" in st.session_state:

        st.write("")
        st.markdown("### ✨ Generated Result")

        st.markdown(
            f"""
            <div class="section-card" style="
                padding:25px;
                line-height:1.8;
                white-space:pre-wrap;
                font-size:15px;
            ">{st.session_state.generated_result}</div>
            """,
            unsafe_allow_html=True
        )

        st.download_button(
            "⬇️ Download Generated Text",
            data=st.session_state.generated_result,
            file_name="generated_text.txt",
            mime="text/plain",
            use_container_width=True
        )

# ---------------- SENTIMENT ANALYZER ----------------

elif page == "Sentiment Analyzer":

    # ===== HERO SECTION =====
    st.markdown("""
    <div style="
        background: linear-gradient(120deg, #172B55 0%, #244A91 55%, #5142A6 100%);
        padding: 35px;
        border-radius: 20px;
        border: 1px solid rgba(150,170,255,0.25);
        margin-bottom: 28px;
        box-shadow: 0 12px 35px rgba(30,60,150,0.18);
    ">
        <div style="color:#AFC5FF; font-size:12px;
                    font-weight:700; letter-spacing:2px;">
            NLP & TEXT ANALYSIS
        </div>
        <h1 style="color:white !important; font-size:36px !important;
                   margin:12px 0 !important;">
            📊 Sentiment Analyzer
        </h1>
        <p style="color:#D8E2FF; font-size:15px; line-height:1.7;">
            Discover the emotional tone behind your words.
            Analyze text using the DistilBERT language model.
        </p>
    </div>
    """, unsafe_allow_html=True)

    # ===== INPUT SECTION =====
    st.markdown("### Enter Text for Analysis")
    st.caption("Paste a sentence, review, feedback or paragraph below.")

    user_text = st.text_area(
        "Your text",
        placeholder="Example: I really enjoyed this experience. The service was excellent...",
        height=180,
        label_visibility="collapsed"
    )

    st.write("")

    # ===== ANALYZE BUTTON =====
    if st.button("🔍 Analyze Sentiment", type="primary", use_container_width=True):

        if not user_text.strip():
            st.warning("Please enter some text first.")

        else:
            with st.spinner("DistilBERT is analyzing your text..."):
                try:
                    _, classifier = load_models()

                    sentiment = classifier(user_text)[0]

                    st.session_state.sentiment_result = {
                        "label": sentiment["label"],
                        "score": sentiment["score"]
                    }

                except Exception as e:
                    st.error(f"Analysis failed: {e}")

    # ===== RESULTS SECTION =====
    if "sentiment_result" in st.session_state:

        result = st.session_state.sentiment_result

        label = result["label"]
        score = result["score"]

        st.write("")
        st.markdown("### Analysis Results")

        col1, col2 = st.columns(2, gap="large")

        with col1:
            st.markdown("""
            <div class="section-card" style="padding:22px;">
                <p style="color:#91A4C5; font-size:12px;
                          font-weight:700; letter-spacing:1px;">
                    DETECTED SENTIMENT
                </p>
            </div>
            """, unsafe_allow_html=True)

            if label == "POSITIVE":
                st.success("😊 POSITIVE")
            else:
                st.error("😞 NEGATIVE")

        with col2:
            st.markdown("""
            <div class="section-card" style="padding:22px;">
                <p style="color:#91A4C5; font-size:12px;
                          font-weight:700; letter-spacing:1px;">
                    CONFIDENCE SCORE
                </p>
            </div>
            """, unsafe_allow_html=True)

            st.metric("Model Confidence", f"{score * 100:.2f}%")

        st.markdown("#### Confidence Level")
        st.progress(score)

        if label == "POSITIVE":
            st.success("The model detected a positive sentiment.")
        else:
            st.error("The model detected a negative sentiment.")

        st.caption(
            "Note: The model classifies text as positive or negative; "
            "it does not detect every emotion."
        )

# ---------------- TEXT SUMMARIZER ----------------
    
elif page == "Text Summarizer":
    
    # ===== HERO SECTION =====
    st.markdown("""
    <div style="
        background: linear-gradient(120deg, #172B55 0%, #244A91 55%, #5142A6 100%);
        padding: 35px;
        border-radius: 20px;
        border: 1px solid rgba(150,170,255,0.25);
        margin-bottom: 28px;
        box-shadow: 0 12px 35px rgba(30,60,150,0.18);
    ">
        <div style="color:#AFC5FF; font-size:12px;
                    font-weight:700; letter-spacing:2px;">
            INTELLIGENT SUMMARIZATION
        </div>
        <h1 style="color:white !important; font-size:36px !important;
                   margin:12px 0 !important;">
            📝 AI Text Summarizer
        </h1>
        <p style="color:#D8E2FF; font-size:15px; line-height:1.7;">
            Turn lengthy information into clear, concise summaries.
            Save time and focus on what matters.
        </p>
    </div>
    """, unsafe_allow_html=True)

    # ===== INPUT SECTION =====
    st.markdown("### Your Original Text")
    st.caption("Paste an article, study notes, report or paragraph to summarize.")

    input_text = st.text_area(
        "Text to summarize",
        placeholder="Paste your article, notes, or a long paragraph here...",
        height=250,
        label_visibility="collapsed"
    )

    word_count = len(input_text.split())
    st.caption(f"Word count: {word_count}")

    st.write("")

    # ===== SUMMARIZE BUTTON =====
    if st.button("✨ Summarize Text", type="primary", use_container_width=True):

        if not input_text.strip():
            st.warning("Please enter some text first.")

        elif word_count < 30:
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

    # ===== SUMMARY RESULT =====
    if "summary_result" in st.session_state:

        st.write("")
        st.markdown("### ✨ Summary Result")

        st.markdown(
            f"""
            <div class="section-card" style="
                padding:25px;
                line-height:1.8;
                white-space:pre-wrap;
                font-size:15px;
            ">{st.session_state.summary_result}</div>
            """,
            unsafe_allow_html=True
        )

        st.download_button(
            "⬇️ Download Summary",
            data=st.session_state.summary_result,
            file_name="text_summary.txt",
            mime="text/plain",
            use_container_width=True
        )

# ---------------- TEXT REWRITER ----------------

elif page == "Text Rewriter":

    # ===== HERO SECTION =====
    st.markdown("""
    <div style="
        background: linear-gradient(120deg, #172B55 0%, #244A91 55%, #5142A6 100%);
        padding: 35px;
        border-radius: 20px;
        border: 1px solid rgba(150,170,255,0.25);
        margin-bottom: 28px;
        box-shadow: 0 12px 35px rgba(30,60,150,0.18);
    ">
        <div style="color:#AFC5FF; font-size:12px;
                    font-weight:700; letter-spacing:2px;">
            AI WRITING ENHANCEMENT
        </div>
        <h1 style="color:white !important; font-size:36px !important;
                   margin:12px 0 !important;">
            📝 AI Text Rewriter
        </h1>
        <p style="color:#D8E2FF; font-size:15px; line-height:1.7;">
            Improve your writing with clearer wording and better flow.
            Preserve your original meaning while enhancing your content.
        </p>
    </div>
    """, unsafe_allow_html=True)

    # ===== INPUT SECTION =====
    st.markdown("### Your Original Text")
    st.caption("Enter the sentence or paragraph you want to improve.")

    input_text = st.text_area(
        "Text to rewrite",
        placeholder="Enter the paragraph or sentence you want to rewrite...",
        height=200,
        label_visibility="collapsed"
    )

    st.write("")

    # ===== REWRITE BUTTON =====
    if st.button("✨ Rewrite Text", type="primary", use_container_width=True):

        if not input_text.strip():
            st.warning("Please enter some text first.")

        else:
            with st.spinner("GPT-2 is rewriting your text..."):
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

    # ===== REWRITTEN RESULT =====
    if "rewritten_result" in st.session_state:

        st.write("")
        st.markdown("### ✨ Rewritten Result")

        st.markdown(
            f"""
            <div class="section-card" style="
                padding:25px;
                line-height:1.8;
                white-space:pre-wrap;
                font-size:15px;
            ">{st.session_state.rewritten_result}</div>
            """,
            unsafe_allow_html=True
        )

        st.download_button(
            "⬇️ Download Rewritten Text",
            data=st.session_state.rewritten_result,
            file_name="rewritten_text.txt",
            mime="text/plain",
            use_container_width=True
        )

