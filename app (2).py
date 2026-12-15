"""
app.py - Streamlit web app for the customer support ticket classifier.
Run locally:  streamlit run app.py
"""
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
from preprocessing import clean_text

st.set_page_config(page_title="Support Ticket Classifier", page_icon="🎧", layout="centered")


BASE_DIR = Path(__file__).resolve().parent


def find_file(filename):
    """Look for a file in model/ first, then next to app.py (works even if uploaded flat)."""
    for folder in (BASE_DIR / "model", BASE_DIR):
        p = folder / filename
        if p.exists():
            return p
    return None


@st.cache_resource
def load_artifacts():
    model_path = find_file("best_model.pkl")
    vec_path = find_file("tfidf_vectorizer.pkl")
    if model_path is None or vec_path is None:
        st.error("Model files not found in the GitHub repo. Upload `best_model.pkl` and "
                 "`tfidf_vectorizer.pkl` inside a folder named `model` (or next to app.py).")
        st.stop()
    model = joblib.load(model_path)
    vectorizer = joblib.load(vec_path)
    name_path = find_file("best_model_name.pkl")
    name = joblib.load(name_path) if name_path else type(model).__name__
    return model, vectorizer, name


model, vectorizer, model_name = load_artifacts()

EXAMPLES = {
    "Choose an example...": "",
    "Refund": "I was charged but the item never arrived, I want my money back",
    "Order": "how can I cancel the order I placed yesterday?",
    "Account": "I forgot my password and can't log in to my profile",
    "Delivery": "what delivery options do you have for my country?",
    "Payment": "my card payment keeps failing at checkout",
    "Invoice": "please send me the invoice for my last purchase",
    "Subscription": "i want to unsubscribe from the newsletter",
}

st.title("🎧 Support Ticket Classifier")
st.write("Type a customer message and the model will predict which support team "
         "it belongs to, such as **refund, order, account, payment or shipping**.")

with st.sidebar:
    st.header("About")
    st.write(f"**Model:** {model_name}")
    st.write("**Features:** TF-IDF (unigrams + bigrams)")
    st.write("**Dataset:** Bitext Customer Support, 11 categories")
    st.markdown("[Dataset source](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset)")

choice = st.selectbox("Try an example", list(EXAMPLES.keys()))
text = st.text_area("Customer message", value=EXAMPLES[choice], height=180,
                    placeholder="e.g. I still have not received my refund")

if st.button("Predict category", type="primary"):
    if not text.strip():
        st.warning("Enter some text first, then press Predict category.")
    else:
        cleaned = clean_text(text)
        if not cleaned:
            st.warning("No meaningful words left after cleaning. Try a longer sentence.")
        else:
            vec = vectorizer.transform([cleaned])
            prediction = model.predict(vec)[0]
            st.success(f"Predicted category: **{prediction.upper()}**")

            if hasattr(model, "predict_proba"):
                probs = model.predict_proba(vec)[0]
                prob_df = (pd.DataFrame({"Category": model.classes_, "Confidence": probs})
                           .sort_values("Confidence", ascending=False))
                st.metric("Confidence", f"{prob_df.iloc[0]['Confidence']:.1%}")
                st.subheader("Top 5 categories")
                st.bar_chart(prob_df.head(5).set_index("Category"))
                st.dataframe(prob_df.style.format({"Confidence": "{:.2%}"}),
                             hide_index=True, width="stretch")
            else:
                st.info("This model does not provide probability scores.")

            with st.expander("See cleaned text (after preprocessing)"):
                st.write(cleaned)
