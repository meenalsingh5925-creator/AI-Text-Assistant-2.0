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
.stApp {
    background: #F4F7FC;
    color: #17233C;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1200px;
}

[data-testid="stSidebar"] {
    background: #101B33;
}

[data-testid="stSidebar"] * {
    color: white !important;
}

.hero {
    background: linear-gradient(120deg, #101B33, #1D3B70, #2563EB);
    padding: 35px;
    border-radius: 18px;
    color: white;
    margin-bottom: 25px;
}

.hero h1 {
    color: white;
    font-size: 36px;
}

.hero p {
    color: #E0EAFE;
    font-size: 16px;
}

.section-card {
    background: white;
    padding: 24px;
    border-radius: 15px;
    border: 1px solid #E2E8F0;
    margin-bottom: 18px;
}

div.stButton > button {
    background: #2563EB;
    color: white;
    border-radius: 9px;
    border: none;
    padding: 10px 22px;
    font-weight: 600;
}

div.stButton > button:hover {
    background: #1D4ED8;
    color: white;
    border: none;
}

[data-testid="stMetric"] {
    background: white;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #E2E8F0;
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

    summarizer = pipeline(
        "summarization",
        model="sshleifer/distilbart-cnn-12-6",
        device=device
    )

    return generator, classifier, summarizer

# ---------------- SIDEBAR ----------------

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

    st.markdown("""
    <div class="hero">
        <h1>Welcome to AI Text Assistant 🤖</h1>
        <p>Your intelligent writing companion for generating,
        analyzing, summarizing and rewriting text.</p>
    </div>
    """, unsafe_allow_html=True)

    st.subheader("Explore Your AI Tools")

    # First row
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        <div class="section-card">
            <h3>✍️ AI Text Generator</h3>
            <p>Generate and continue text using GPT-2.</p>
        </div>
        """, unsafe_allow_html=True)

        if st.button("Open Text Generator", use_container_width=True,
                     on_click=navigate_to, args=("Text Generator",)):
            pass

    with col2:
        st.markdown("""
        <div class="section-card">
            <h3>📊 Sentiment Analyzer</h3>
            <p>Analyze text and identify positive or negative sentiment.</p>
        </div>
        """, unsafe_allow_html=True)

        if st.button("Open Sentiment Analyzer", use_container_width=True,
                     on_click=navigate_to, args=("Sentiment Analyzer",)):
            pass

    # Second row
    col3, col4 = st.columns(2)

    with col3:
        st.markdown("""
        <div class="section-card">
            <h3>📝 AI Text Summarizer</h3>
            <p>Convert lengthy paragraphs into concise summaries.</p>
        </div>
        """, unsafe_allow_html=True)

        if st.button("Open Text Summarizer", use_container_width=True,
                     on_click=navigate_to, args=("Text Summarizer",)):
            pass

    with col4:
        st.markdown("""
        <div class="section-card">
            <h3>✨ AI Text Rewriter</h3>
            <p>Rewrite content with improved clarity and wording.</p>
        </div>
        """, unsafe_allow_html=True)

        if st.button("Open Text Rewriter", use_container_width=True,
                     on_click=navigate_to, args=("Text Rewriter",)):
            pass

    st.subheader("Technologies Used")

    tech1, tech2, tech3 = st.columns(3)

    tech1.metric("Language", "Python")
    tech2.metric("AI Framework", "Transformers")
    tech3.metric("AI Models", "GPT-2 + DistilBERT + DistilBART")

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
                    generator, _, _ = load_models()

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
                    _, classifier, _ = load_models()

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
                    generator, _, _ = load_models()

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



