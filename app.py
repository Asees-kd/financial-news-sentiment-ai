import streamlit as st
import torch
import requests
import pandas as pd
from transformers import BertTokenizer, BertForSequenceClassification
import torch.nn.functional as F

# ---------------------
# PAGE CONFIG
# ---------------------

st.set_page_config(page_title="Financial Sentiment AI", page_icon="📈", layout="wide")

# ---------------------
# CUSTOM STYLING
# ---------------------

st.markdown("""
<style>

.stApp {
    background: linear-gradient(135deg,#f8fbff,#eef3ff);
}

footer {visibility: hidden;}

.stButton>button {
    background-color: #1f77b4;
    color: white;
    border-radius: 8px;
    height: 3em;
    width: 100%;
    font-weight: 600;
}

.stButton>button:hover {
    background-color: #135c91;
}

</style>
""", unsafe_allow_html=True)

# ---------------------
# HEADER
# ---------------------

st.markdown("""
<h1 style='text-align:center;'>
📈 AI Financial News Sentiment Analyzer
</h1>

<p style='text-align:center; color:gray;'>
Analyze financial headlines using a fine-tuned BERT model
</p>
""", unsafe_allow_html=True)

st.divider()

# ---------------------
# SIDEBAR ABOUT PANEL
# ---------------------

st.sidebar.title("🤖 About This AI")

st.sidebar.info(
"""
This AI model classifies financial headlines into:

• Positive 📈  
• Neutral 😐  
• Negative 📉  

Built using:

• BERT  
• PyTorch  
• Transformers  
• Streamlit
"""
)

# ---------------------
# LOAD MODEL
# ---------------------

model_path = "models/financial_bert"

tokenizer = BertTokenizer.from_pretrained(model_path)
model = BertForSequenceClassification.from_pretrained(model_path)

labels = {
    0: "Negative 📉",
    1: "Neutral 😐",
    2: "Positive 📈"
}

# ---------------------
# TOP ACTION BUTTONS
# ---------------------

top1, top2 = st.columns([2,1])

with top1:
    st.subheader("✏️ Analyze Your Own Headline")

with top2:
    fetch_news = st.button("📰 Fetch Latest Financial News")

# ---------------------
# INPUT SECTION
# ---------------------

col1, col2 = st.columns([2,1])

with col1:

    with st.container(border=True):

        text = st.text_area(
            "Enter financial news headline",
            placeholder="Example: Tesla shares surge after strong earnings report"
        )

        analyze = st.button("🔍 Analyze Sentiment")

# ---------------------
# PREDICTION
# ---------------------

if analyze:

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True
    )

    outputs = model(**inputs)

    probs = F.softmax(outputs.logits, dim=1)

    prediction = torch.argmax(probs).item()

    confidence = probs[0][prediction].item()

    st.divider()

    st.markdown("## 📊 Sentiment Prediction")

    c1, c2 = st.columns(2)

    with c1:

        if prediction == 2:
            st.success(labels[prediction])
        elif prediction == 1:
            st.warning(labels[prediction])
        else:
            st.error(labels[prediction])

        st.metric("Model Confidence", f"{confidence:.2f}")

    with c2:

        chart_data = pd.DataFrame(
            {
                "Sentiment": ["Negative", "Neutral", "Positive"],
                "Probability": probs.detach().numpy()[0]
            }
        )

        st.bar_chart(chart_data.set_index("Sentiment"))

# ---------------------
# LIVE NEWS SECTION
# ---------------------

if fetch_news:

    st.divider()

    st.header("📰 Live Financial News Sentiment")


    API_KEY = st.secrets["NEWS_API_KEY"]

    url = f"https://newsapi.org/v2/everything?q=finance&language=en&pageSize=5&apiKey={API_KEY}"

    response = requests.get(url)

    articles = response.json()["articles"]

    for article in articles:

        headline = article["title"]

        inputs = tokenizer(
            headline,
            return_tensors="pt",
            truncation=True,
            padding=True
        )

        outputs = model(**inputs)

        probs = F.softmax(outputs.logits, dim=1)

        prediction = torch.argmax(probs).item()

        colA, colB = st.columns([4,1])

        with colA:
            st.markdown(f"**{headline}**")

        with colB:
            if prediction == 2:
                st.success("Positive 📈")
            elif prediction == 1:
                st.warning("Neutral 😐")
            else:
                st.error("Negative 📉")

        st.divider()



