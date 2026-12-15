"""
preprocessing.py
Shared text-cleaning function. Used by BOTH train_model.py and app.py
so the text is cleaned in exactly the same way during training and prediction.
"""
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Download NLTK resources once (quietly). Needed on a fresh machine / Streamlit Cloud.
for resource, path in [("stopwords", "corpora/stopwords"),
                       ("wordnet", "corpora/wordnet"),
                       ("omw-1.4", "corpora/omw-1.4")]:
    try:
        nltk.data.find(path)
    except LookupError:
        nltk.download(resource, quiet=True)

# Keep negation words: "not received" and "received" mean different things.
STOP_WORDS = set(stopwords.words("english")) - {"not", "no", "nor"}
LEMMATIZER = WordNetLemmatizer()


def clean_text(text: str) -> str:
    """
    Steps:
    1. Lowercase            -> "Market" and "market" become the same word
    2. Remove placeholders like {{Order Number}} and URLs/emails
    3. Remove numbers and punctuation -> keep only letters
    4. Tokenize (split on spaces)
    5. Remove stopwords     -> drop common words like "the", "is", "and"
    6. Remove very short words (1-2 letters)
    7. Lemmatize            -> "companies" -> "company", "markets" -> "market"
    """
    text = str(text).lower()
    text = re.sub(r"\{\{.*?\}\}", " ", text)   # dataset placeholders e.g. {{Order Number}}
    text = re.sub(r"http\S+|www\.\S+|\S+@\S+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    tokens = text.split()
    tokens = [t for t in tokens if t not in STOP_WORDS and len(t) > 2]
    tokens = [LEMMATIZER.lemmatize(t) for t in tokens]
    return " ".join(tokens)
