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
    
@st.cache_resource
def load_rewriter():
    device = 0 if torch.cuda.is_available() else -1

    rewriter = pipeline(
        "text2text-generation",
        model="google/flan-t5-small",
        device=device
    )

    return rewriter

@st.cache_resource
def load_summarizer():
    device = 0 if torch.cuda.is_available() else -1

    summarizer = pipeline(
        "summarization",
        model="sshleifer/distilbart-cnn-12-6",
        device=device
    )

    return summarizer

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
        "Text Rewriter",
        "Text Statistics",
        "Keyword Extractor",
        "Grammar Checker",
        "AI Email Writer",
        "Text Similarity Checker",
        "About Project"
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
        <div style="color:#AFC5FF;font-size:13px;font-weight:700;letter-spacing:2px;margin-bottom:16px;">
            YOUR AI-POWERED WORKSPACE
        </div>
        <h1 style="color:#FFFFFF !important;font-size:42px !important;margin:0 !important;font-weight:800 !important;letter-spacing:-1px;line-height:1.2;">
            Write Smarter with AI.
        </h1>
        <p style="color:#D8E2FF !important;font-size:16px;margin-top:16px;max-width:650px;line-height:1.7;">
            Your Ideas. Powered by Intelligence.<br>
            Generate, analyze, summarize, rewrite and improve your text
            with one intelligent writing workspace.
        </p>
    </div>
    """, unsafe_allow_html=True)

    # ===== SECTION HEADING =====
    st.markdown("## Explore AI Tools")

    st.markdown("""
    <p style="color:#91A4C5;font-size:14px;">
        Explore all the tools available in your AI Text Assistant.
    </p>
    """, unsafe_allow_html=True)

    st.write("")

    # ===== ROW 1 =====
    col1, col2 = st.columns(2, gap="large")

    with col1:
        st.markdown("""
        <div class="ai-card">
            <div style="font-size:32px;margin-bottom:14px;">✍️</div>
            <h3>AI Text Generator</h3>
            <p>Create engaging content, creative ideas and paragraphs using GPT-2 text generation.</p>
            <div style="color:#83A7FF;font-size:12px;font-weight:600;margin-top:18px;">AI CONTENT GENERATION</div>
        </div>
        """, unsafe_allow_html=True)

        st.button("Open Text Generator →", key="home_generator", use_container_width=True, on_click=navigate_to, args=("Text Generator",))

    with col2:
        st.markdown("""
        <div class="ai-card">
            <div style="font-size:32px;margin-bottom:14px;">🧠</div>
            <h3>Sentiment Analyzer</h3>
            <p>Analyze text and identify positive, negative or neutral emotional tone.</p>
            <div style="color:#83A7FF;font-size:12px;font-weight:600;margin-top:18px;">NLP & SENTIMENT ANALYSIS</div>
        </div>
        """, unsafe_allow_html=True)

        st.button("Open Sentiment Analyzer →", key="home_sentiment", use_container_width=True, on_click=navigate_to, args=("Sentiment Analyzer",))

    st.write("")

    # ===== ROW 2 =====
    col1, col2 = st.columns(2, gap="large")

    with col1:
        st.markdown("""
        <div class="ai-card">
            <div style="font-size:32px;margin-bottom:14px;">📄</div>
            <h3>AI Text Summarizer</h3>
            <p>Convert lengthy information into concise, meaningful and easy-to-read summaries.</p>
            <div style="color:#83A7FF;font-size:12px;font-weight:600;margin-top:18px;">INTELLIGENT SUMMARIZATION</div>
        </div>
        """, unsafe_allow_html=True)

        st.button("Open Text Summarizer →", key="home_summarizer", use_container_width=True, on_click=navigate_to, args=("Text Summarizer",))

    with col2:
        st.markdown("""
        <div class="ai-card">
            <div style="font-size:32px;margin-bottom:14px;">✨</div>
            <h3>AI Text Rewriter</h3>
            <p>Improve your writing with clearer wording while preserving its original meaning.</p>
            <div style="color:#83A7FF;font-size:12px;font-weight:600;margin-top:18px;">AI WRITING ENHANCEMENT</div>
        </div>
        """, unsafe_allow_html=True)

        st.button("Open Text Rewriter →", key="home_rewriter", use_container_width=True, on_click=navigate_to, args=("Text Rewriter",))

    st.write("")

    # ===== ROW 3 =====
    col1, col2 = st.columns(2, gap="large")

    with col1:
        st.markdown("""
        <div class="ai-card">
            <div style="font-size:32px;margin-bottom:14px;">📊</div>
            <h3>Text Statistics</h3>
            <p>Explore word counts, character counts, sentence counts and reading time.</p>
            <div style="color:#83A7FF;font-size:12px;font-weight:600;margin-top:18px;">TEXT ANALYTICS</div>
        </div>
        """, unsafe_allow_html=True)

        st.button("Open Text Statistics →", key="home_statistics", use_container_width=True, on_click=navigate_to, args=("Text Statistics",))

    with col2:
        st.markdown("""
        <div class="ai-card">
            <div style="font-size:32px;margin-bottom:14px;">🔑</div>
            <h3>Keyword Extractor</h3>
            <p>Identify frequently used and important keywords from your content.</p>
            <div style="color:#83A7FF;font-size:12px;font-weight:600;margin-top:18px;">KEYWORD ANALYSIS</div>
        </div>
        """, unsafe_allow_html=True)

        st.button("Open Keyword Extractor →", key="home_keywords", use_container_width=True, on_click=navigate_to, args=("Keyword Extractor",))

    st.write("")

    # ===== ROW 4 =====
    col1, col2 = st.columns(2, gap="large")

    with col1:
        st.markdown("""
        <div class="ai-card">
            <div style="font-size:32px;margin-bottom:14px;">📝</div>
            <h3>Grammar Checker</h3>
            <p>Detect common writing mistakes and improve basic grammar and formatting.</p>
            <div style="color:#83A7FF;font-size:12px;font-weight:600;margin-top:18px;">WRITING IMPROVEMENT</div>
        </div>
        """, unsafe_allow_html=True)

        st.button("Open Grammar Checker →", key="home_grammar", use_container_width=True, on_click=navigate_to, args=("Grammar Checker",))

    with col2:
        st.markdown("""
        <div class="ai-card">
            <div style="font-size:32px;margin-bottom:14px;">📧</div>
            <h3>AI Email Writer</h3>
            <p>Prepare structured and professional emails for different communication needs.</p>
            <div style="color:#83A7FF;font-size:12px;font-weight:600;margin-top:18px;">SMART COMMUNICATION</div>
        </div>
        """, unsafe_allow_html=True)

        st.button("Open AI Email Writer →", key="home_email", use_container_width=True, on_click=navigate_to, args=("AI Email Writer",))

    st.write("")

    # ===== ROW 5 =====
    col1, col2 = st.columns(2, gap="large")

    with col1:
        st.markdown("""
        <div class="ai-card">
            <div style="font-size:32px;margin-bottom:14px;">🔍</div>
            <h3>Text Similarity Checker</h3>
            <p>Compare two texts and measure their lexical similarity.</p>
            <div style="color:#83A7FF;font-size:12px;font-weight:600;margin-top:18px;">COMPARATIVE TEXT ANALYSIS</div>
        </div>
        """, unsafe_allow_html=True)

        st.button("Open Similarity Checker →", key="home_similarity", use_container_width=True, on_click=navigate_to, args=("Text Similarity Checker",))

    with col2:
        st.markdown("""
        <div class="ai-card">
            <div style="font-size:32px;margin-bottom:14px;">🤖</div>
            <h3>About Project</h3>
            <p>Learn about the technologies, AI models and development behind this project.</p>
            <div style="color:#83A7FF;font-size:12px;font-weight:600;margin-top:18px;">PROJECT OVERVIEW</div>
        </div>
        """, unsafe_allow_html=True)

        st.button("Explore Project →", key="home_about", use_container_width=True, on_click=navigate_to, args=("About Project",))

    # ===== FOOTER =====
    st.write("")
    st.markdown("---")

    st.markdown("""
    <div style="text-align:center;padding:20px 0 5px 0;">
        <p style="color:#8192B1;font-size:12px;font-weight:600;letter-spacing:1px;">
            POWERED BY PYTHON · STREAMLIT · HUGGING FACE
        </p>
        <p style="color:#647797;font-size:12px;">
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
                    summarizer = load_summarizer()
                    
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

    st.markdown("### Your Original Text")
    st.caption("Enter the sentence or paragraph you want to improve.")

    input_text = st.text_area(
        "Text to rewrite",
        placeholder="Enter the paragraph or sentence you want to rewrite...",
        height=200,
        label_visibility="collapsed"
    )

    st.write("")

    if st.button("✨ Rewrite Text", type="primary", use_container_width=True):

        if not input_text.strip():
            st.warning("Please enter some text first.")

        else:
            with st.spinner("AI is improving your writing..."):
                try:
                    rewriter = load_rewriter()

                    prompt = (
                        "Rewrite the following text in clear, natural "
                        "and grammatically correct English. "
                        "Preserve the original meaning. "
                        "Return only the rewritten text: "
                        + input_text
                    )

                    rewritten = rewriter(
                        prompt,
                        max_new_tokens=128,
                        num_return_sequences=1,
                        do_sample=False,
                        num_beams=4,
                        repetition_penalty=1.2,
                        truncation=True
                    )

                    result = rewritten[0]["generated_text"].strip()

                    if result:
                        st.session_state.rewritten_result = result
                    else:
                        st.error("The model returned an empty result.")

                except Exception as e:
                    st.error(f"Rewriting failed: {e}")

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


elif page == "Text Statistics":

    st.markdown("""
    <div style="
        background: linear-gradient(120deg, #172B55 0%, #244A91 55%, #5142A6 100%);
        padding: 35px;
        border-radius: 20px;
        border: 1px solid rgba(150,170,255,0.25);
        margin-bottom: 28px;
        box-shadow: 0 12px 35px rgba(30,60,150,0.18);
    ">
        <div style="color:#AFC5FF; font-size:12px; font-weight:700; letter-spacing:2px;">
            TEXT ANALYTICS
        </div>
        <h1 style="color:white !important; font-size:36px !important; margin:12px 0 !important;">
            📊 Text Statistics
        </h1>
        <p style="color:#D8E2FF; font-size:15px; line-height:1.7;">
            Explore word counts, readability and detailed text insights.
        </p>
    </div>
    """, unsafe_allow_html=True)

    text_input = st.text_area(
        "Enter your text",
        placeholder="Paste your text here...",
        height=220,
        key="statistics_input"
    )

    if st.button(
        "📊 Analyze Text",
        type="primary",
        use_container_width=True
    ):

        if not text_input.strip():
            st.warning("Please enter some text before analyzing.")

        else:
            import re
            import math

            words = re.findall(r"\b[\w'-]+\b", text_input)
            sentences = re.findall(r"[.!?]+(?=\s|$)", text_input)
            paragraphs = [p for p in text_input.split("\n") if p.strip()]

            word_count = len(words)
            character_count = len(text_input)
            characters_without_spaces = len(
                re.sub(r"\s", "", text_input)
            )
            sentence_count = len(sentences)
            paragraph_count = len(paragraphs)

            average_word_length = (
                sum(len(word) for word in words) / word_count
                if word_count else 0
            )

            reading_time = max(1, math.ceil(word_count / 200))

            st.markdown("### 📈 Analysis Overview")

            c1, c2, c3 = st.columns(3)

            c1.metric("Words", word_count)
            c2.metric("Characters", character_count)
            c3.metric("Sentences", sentence_count)

            c4, c5, c6 = st.columns(3)

            c4.metric("Paragraphs", paragraph_count)
            c5.metric("Avg. Word Length", f"{average_word_length:.1f}")
            c6.metric("Reading Time", f"{reading_time} min")

            st.markdown("---")
            st.markdown("### 📝 Additional Information")

            st.write(
                f"Characters without spaces: **{characters_without_spaces}**"
            )
            st.write(
                "Estimated reading speed: **200 words/minute**"
            )


elif page == "Keyword Extractor":
    
    st.markdown("""
    <div style="background:linear-gradient(120deg,#172B55 0%,#244A91 55%,#5142A6 100%);padding:35px;border-radius:20px;border:1px solid rgba(150,170,255,0.25);margin-bottom:28px;box-shadow:0 12px 35px rgba(30,60,150,0.18);">
        <div style="color:#AFC5FF;font-size:12px;font-weight:700;letter-spacing:2px;">NLP & TEXT ANALYSIS</div>
        <h1 style="color:white !important;font-size:36px !important;margin:12px 0 !important;">🔑 Keyword Extractor</h1>
        <p style="color:#D8E2FF;font-size:15px;line-height:1.7;">Discover important words and identify recurring themes in your content.</p>
    </div>
    """, unsafe_allow_html=True)
    
    import re
    from collections import Counter

    text_input = st.text_area(
        "Enter your text",
        placeholder="Paste an article or paragraph...",
        height=220
    )

    top_n = st.slider("Number of keywords", 5, 20, 10)

    if st.button("🔍 Extract Keywords", type="primary", use_container_width=True):
        
        if not text_input.strip():
            st.warning("Please enter some text.")

        else:
            stop_words = {
                "the", "is", "are", "was", "were", "a", "an", "and",
                "or", "but", "in", "on", "at", "to", "for", "of",
                "with", "by", "from", "as", "it", "this", "that",
                "these", "those", "be", "been", "being", "have",
                "has", "had", "do", "does", "did", "will", "would",
                "could", "should", "can", "may", "might", "we",
                "you", "they", "he", "she", "i", "their", "our",
                "your", "its", "them", "there", "here", "not"
            }

            words = re.findall(r"\b[a-zA-Z]{3,}\b", text_input.lower())

            keywords = [
                word for word in words
                if word not in stop_words
            ]

            counts = Counter(keywords).most_common(top_n)

            st.session_state.keyword_result = counts

    if "keyword_result" in st.session_state and st.session_state.keyword_result:

        st.markdown("### Extracted Keywords")

        for word, frequency in st.session_state.keyword_result:
            st.write(f"**{word.capitalize()}** — {frequency} occurrences")
            st.progress(frequency / st.session_state.keyword_result[0][1])

        keyword_text = "\n".join(
            f"{word}: {frequency}"
            for word, frequency in st.session_state.keyword_result
        )

        st.download_button(
            "⬇️ Download Keywords",
            data=keyword_text,
            file_name="extracted_keywords.txt",
            mime="text/plain"
        )


elif page == "Grammar Checker":

    st.markdown("""
    <div style="background:linear-gradient(120deg,#172B55 0%,#244A91 55%,#5142A6 100%);padding:35px;border-radius:20px;border:1px solid rgba(150,170,255,0.25);margin-bottom:28px;box-shadow:0 12px 35px rgba(30,60,150,0.18);">
        <div style="color:#AFC5FF;font-size:12px;font-weight:700;letter-spacing:2px;">WRITING IMPROVEMENT</div>
        <h1 style="color:white !important;font-size:36px !important;margin:12px 0 !important;">📝 Grammar Checker</h1>
        <p style="color:#D8E2FF;font-size:15px;line-height:1.7;">Identify common writing mistakes and improve the clarity of your text.</p>
    </div>
    """, unsafe_allow_html=True)

    import re

    original_text = st.text_area(
        "Enter text to check",
        placeholder="Write or paste your text here...",
        height=220
    )

    if st.button("✨ Check Writing", type="primary", use_container_width=True):

        if not original_text.strip():
            st.warning("Please enter some text.")

        else:
            corrected = original_text
            suggestions = []

            # Correct common spelling mistakes
            corrections = {
                "teh": "the",
                "recieve": "receive",
                "seperate": "separate",
                "definately": "definitely",
                "occured": "occurred",
                "untill": "until",
                "thier": "their",
                "wich": "which"
            }

            for wrong, right in corrections.items():
                pattern = re.compile(r"\b" + wrong + r"\b", re.IGNORECASE)

                if pattern.search(corrected):
                    corrected = pattern.sub(right, corrected)
                    suggestions.append(
                        f"Changed '{wrong}' to '{right}'."
                    )

            # Correct repeated words
            repeated = re.findall(
                r"\b(\w+)\s+\1\b",
                corrected,
                re.IGNORECASE
            )

            if repeated:
                corrected = re.sub(
                    r"\b(\w+)\s+\1\b",
                    r"\1",
                    corrected,
                    flags=re.IGNORECASE
                )
                suggestions.append("Removed repeated consecutive words.")

            # Remove spaces before punctuation
            if re.search(r"\s+[,;.!?]", corrected):
                corrected = re.sub(r"\s+([,;.!?])", r"\1", corrected)
                suggestions.append("Removed unnecessary spaces before punctuation.")

            # Capitalize the beginning
            if corrected and corrected[0].islower():
                corrected = corrected[0].upper() + corrected[1:]
                suggestions.append("Capitalized the beginning of the text.")

            # Capitalize standalone I
            if re.search(r"\bi\b", corrected):
                corrected = re.sub(r"\bi\b", "I", corrected)
                suggestions.append("Capitalized the pronoun 'I'.")

            st.session_state.grammar_original = original_text
            st.session_state.grammar_corrected = corrected
            st.session_state.grammar_suggestions = suggestions

    if "grammar_corrected" in st.session_state:

        st.markdown("### Checked Text")

        st.text_area(
            "Suggested version",
            value=st.session_state.grammar_corrected,
            height=180
        )

        if st.session_state.grammar_suggestions:
            st.markdown("### Suggestions")

            for suggestion in st.session_state.grammar_suggestions:
                st.success(suggestion)

        else:
            st.success("No supported common mistakes were detected.")

        st.download_button(
            "⬇️ Download Checked Text",
            data=st.session_state.grammar_corrected,
            file_name="checked_text.txt",
            mime="text/plain"
        )

        st.caption(
            "This is a basic rule-based checker. It does not detect "
            "all grammar, spelling or contextual errors."
        )


elif page == "AI Email Writer":

    st.markdown("""
    <div style="background:linear-gradient(120deg,#172B55 0%,#244A91 55%,#5142A6 100%);padding:35px;border-radius:20px;border:1px solid rgba(150,170,255,0.25);margin-bottom:28px;box-shadow:0 12px 35px rgba(30,60,150,0.18);">
        <div style="color:#AFC5FF;font-size:12px;font-weight:700;letter-spacing:2px;">AI COMMUNICATION ASSISTANT</div>
        <h1 style="color:white !important;font-size:36px !important;margin:12px 0 !important;">📧 AI Email Writer</h1>
        <p style="color:#D8E2FF;font-size:15px;line-height:1.7;">Create polished and professional emails for everyday communication.</p>
    </div>
    """, unsafe_allow_html=True)

    recipient = st.text_input("Recipient", placeholder="Example: Hiring Manager")
    purpose = st.text_area(
        "What is the email about?",
        placeholder="Describe what you want to communicate...",
        height=120
    )

    tone = st.selectbox(
        "Choose email tone",
        ["Professional", "Friendly", "Formal", "Polite"]
    )

    if st.button("✨ Create Email", type="primary", use_container_width=True):

        if not purpose.strip():
            st.warning("Please describe the purpose of your email.")

        else:
            greeting = {
                "Professional": "Dear",
                "Friendly": "Hello",
                "Formal": "Respected",
                "Polite": "Dear"
            }

            closing = {
                "Professional": "Best regards,",
                "Friendly": "Best,",
                "Formal": "Yours sincerely,",
                "Polite": "Kind regards,"
            }

            email = f"""Subject: Regarding {purpose[:55].strip()}

{greeting[tone]} {recipient.strip() or "Sir/Madam"},

I hope you are doing well.

{purpose.strip()}

Thank you for your time and consideration. I look forward to hearing from you.

{closing[tone]}
Your Name"""

            st.session_state.email_result = email

    if "email_result" in st.session_state:

        st.markdown("### Your Email")

        st.text_area(
            "Generated Email",
            value=st.session_state.email_result,
            height=300
        )

        st.download_button(
            "⬇️ Download Email",
            data=st.session_state.email_result,
            file_name="professional_email.txt",
            mime="text/plain"
        )

        st.caption(
            "This version uses a structured email template, not an AI language model."
        )


elif page == "Text Similarity Checker":

    st.markdown("""
    <div style="background:linear-gradient(120deg,#172B55 0%,#244A91 55%,#5142A6 100%);padding:35px;border-radius:20px;border:1px solid rgba(150,170,255,0.25);margin-bottom:28px;box-shadow:0 12px 35px rgba(30,60,150,0.18);">
        <div style="color:#AFC5FF;font-size:12px;font-weight:700;letter-spacing:2px;">COMPARATIVE TEXT ANALYSIS</div>
        <h1 style="color:white !important;font-size:36px !important;margin:12px 0 !important;">🔍 Text Similarity Checker</h1>
        <p style="color:#D8E2FF;font-size:15px;line-height:1.7;">Compare two texts and measure their lexical similarity using NLP techniques.</p>
    </div>
    """, unsafe_allow_html=True)

    from difflib import SequenceMatcher
    import re

    col1, col2 = st.columns(2)

    with col1:
        text1 = st.text_area(
            "First Text",
            placeholder="Enter the first text...",
            height=220
        )

    with col2:
        text2 = st.text_area(
            "Second Text",
            placeholder="Enter the second text...",
            height=220
        )

    if st.button("📊 Compare Texts", type="primary", use_container_width=True):

        if not text1.strip() or not text2.strip():
            st.warning("Please enter both texts.")

        else:
            sequence_score = SequenceMatcher(
                None,
                text1.lower(),
                text2.lower()
            ).ratio()

            words1 = set(re.findall(r"\b\w+\b", text1.lower()))
            words2 = set(re.findall(r"\b\w+\b", text2.lower()))

            union = words1 | words2
            intersection = words1 & words2

            jaccard_score = (
                len(intersection) / len(union)
                if union else 0
            )

            st.session_state.similarity_result = {
                "sequence": sequence_score,
                "jaccard": jaccard_score
            }

    if "similarity_result" in st.session_state:

        result = st.session_state.similarity_result

        st.markdown("### Similarity Results")

        c1, c2 = st.columns(2)

        c1.metric(
            "Sequence Similarity",
            f"{result['sequence'] * 100:.2f}%"
        )

        c2.metric(
            "Word Similarity (Jaccard)",
            f"{result['jaccard'] * 100:.2f}%"
        )

        st.progress(result["sequence"])

        st.caption(
            "These scores measure surface-level textual similarity, "
            "not semantic meaning or plagiarism."
        )


elif page == "About Project":
    
    st.markdown("""
    <div style="background:linear-gradient(120deg,#172B55 0%,#244A91 55%,#5142A6 100%);padding:35px;border-radius:20px;border:1px solid rgba(150,170,255,0.25);margin-bottom:28px;box-shadow:0 12px 35px rgba(30,60,150,0.18);">
        <div style="color:#AFC5FF;font-size:12px;font-weight:700;letter-spacing:2px;">PROJECT OVERVIEW</div>
        <h1 style="color:white !important;font-size:36px !important;margin:12px 0 !important;">🤖 About AI Text Assistant</h1>
        <p style="color:#D8E2FF;font-size:15px;line-height:1.7;">Discover the technology, AI models and development behind this intelligent writing workspace.</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### Project Overview")

    st.write("""
    AI Text Assistant is a multi-tool application designed to help
    users generate, analyze, summarize and improve written content.

    It combines natural language processing, machine learning
    and Python-based text processing in one interactive workspace.
    """)

    st.markdown("### AI Models")

    st.markdown("""
    - **GPT-2:** Text generation and experimental text rewriting.
    - **DistilBERT:** Sentiment classification.
    - **DistilBART:** Text summarization.
    """)

    st.markdown("### Technologies Used")

    st.markdown("""
    - Python
    - Streamlit
    - Hugging Face Transformers
    - PyTorch
    - Natural Language Processing
    - Regular Expressions and Python text processing
    """)

    st.markdown("### Project Links")

    st.markdown(
        "[GitHub Repository](https://github.com/meenalsingh5925-creator/AI-Text-Assistant-2.0)"
    )

    st.markdown(
        "[Live Application](https://ai-text-assistant-20-lnunxqwzkjnxegng9gywsr.streamlit.app/)"
    )

    st.markdown("---")

    st.caption("AI Text Assistant | Built with Python, Streamlit and Hugging Face")

