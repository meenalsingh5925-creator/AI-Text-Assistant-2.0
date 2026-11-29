
import streamlit as st
from transformers import pipeline
import torch

st.set_page_config(
    page_title="AI Text Assistant",
    page_icon="🤖",
    layout="wide"
)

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


generator, classifier = load_models()

st.title("🤖 AI Text Assistant")
st.write(
    "Your intelligent writing companion powered by "
    "Hugging Face Transformers and NLP."
)

st.divider()

st.subheader("✍️ Enter Your Text")

user_text = st.text_area(
    "Your input",
    placeholder="Enter a sentence or paragraph here...",
    height=150
)

if st.button("✨ Analyze & Generate", type="primary"):

    if not user_text.strip():
        st.warning("Please enter some text first.")

    else:
        with st.spinner("AI is processing your text..."):

            sentiment = classifier(user_text)[0]

            generated = generator(
                user_text,
                max_new_tokens=50,
                num_return_sequences=1,
                pad_token_id=generator.tokenizer.eos_token_id
            )

            sentiment_label = sentiment["label"]
            sentiment_score = sentiment["score"] * 100
            generated_text = generated[0]["generated_text"]

        st.divider()

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("📊 Sentiment Analysis")
            st.write("Detected Sentiment:")

            if sentiment_label == "POSITIVE":
                st.success("😊 POSITIVE")
            else:
                st.error("😞 NEGATIVE")

            st.write(f"Confidence: {sentiment_score:.2f}%")
            st.progress(float(sentiment["score"]))

        with col2:
            st.subheader("✍️ AI Text Continuation")
            st.write(generated_text)



