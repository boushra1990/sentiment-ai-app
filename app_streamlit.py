import streamlit as st
from transformers import pipeline
import os

# إخفاء التحذير
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

st.set_page_config(page_title="Sentiment App", page_icon="🧠")

st.title("🧠 Sentiment Analysis App")
st.write("Analyze text in English, Arabic, or Turkish")

# تحميل الموديل مرة واحدة فقط
@st.cache_resource
def load_model():
    return pipeline(
        "sentiment-analysis",
        model="nlptown/bert-base-multilingual-uncased-sentiment"
    )

classifier = load_model()

# تحويل النجوم إلى مشاعر
def convert_label(label):
    stars = int(label.split()[0])
    
    if stars >= 4:
        return "Positive 😊", "green"
    elif stars == 3:
        return "Neutral 😐", "orange"
    else:
        return "Negative 😡", "red"

# إدخال المستخدم
user_input = st.text_area("✍️ Enter your text:")

if st.button("Analyze"):
    if user_input.strip() == "":
        st.warning("Please enter some text")
    else:
        with st.spinner("Analyzing... ⏳"):
            result = classifier(user_input)[0]

        sentiment, color = convert_label(result['label'])
        score = round(result['score'], 2)

        st.subheader("📊 Result:")

        if color == "green":
            st.success(sentiment)
        elif color == "red":
            st.error(sentiment)
        else:
            st.warning(sentiment)

        st.write(f"⭐ Confidence: {score}")
        st.write(f"🔢 Raw output: {result['label']}")