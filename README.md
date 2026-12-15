# NLP Semester Project: Customer Support Ticket Classification

A complete NLP system that reads a customer support message and predicts which of
**11 categories** it belongs to (ACCOUNT, CANCEL, CONTACT, DELIVERY, FEEDBACK, INVOICE,
ORDER, PAYMENT, REFUND, SHIPPING, SUBSCRIPTION), so tickets can be routed to the right team.
It runs as a Streamlit web app.

## Dataset
- **Name:** Bitext Customer Support Training Dataset (about 26,800 messages, 11 categories)
- **Source link:** https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset
- **Publisher:** Bitext Innovations, licence CDLA-Sharing 1.0
- **Input column:** `instruction` (customer message)  |  **Target column:** `category`
- Other columns (`flags`, `intent`, `response`) are not used.

## Project structure
```
customer-support-classifier/
├── NLP_Project_Notebook.ipynb  # step-by-step notebook with all outputs (for presentation)
├── preprocessing.py     # shared clean_text() function
├── train_model.py       # loading, EDA, cleaning, TF-IDF, training, evaluation, saving
├── app.py               # Streamlit web app
├── requirements.txt
├── data/                # put the downloaded dataset CSV here
├── model/               # best_model.pkl, tfidf_vectorizer.pkl
└── results/             # confusion matrices, comparison chart, reports
```

---

## Step-by-step guide

### Step 1: Set up the environment
```bash
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # Mac/Linux
pip install -r requirements.txt
```

### Step 2: Dataset (already included in `data/`)
The CSV is already in the `data/` folder. If you ever need to download it again:
1. Open https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset
2. Click **Files and versions** and download the `.csv` file
   (also on GitHub: https://github.com/bitext/customer-support-llm-chatbot-training-dataset)
3. Create a folder named `data` inside the project and put the CSV in it

### Step 3: Train the models
```bash
python train_model.py
```
This one command does everything below and prints the results:
1. Loads the CSV from `data/` and keeps the `instruction` and `category` columns
2. Shows dataset info, first rows and class distribution (`results/class_distribution.png`)
3. Checks missing values and duplicates, then removes them
4. Cleans the text (see Preprocessing below)
5. Splits data 80% train / 20% test (stratified)
6. Converts text to numbers with TF-IDF
7. Trains Multinomial Naive Bayes, Logistic Regression and Linear SVM
8. Evaluates each with Accuracy, Precision, Recall, F1-score and Confusion Matrix
9. Compares models and selects the best by macro F1-score
10. Saves `model/best_model.pkl` and `model/tfidf_vectorizer.pkl`

### Step 4: Run the app locally
```bash
streamlit run app.py
```
Open http://localhost:8501, type a customer message and click **Predict category**.

### Step 5: Upload to GitHub
```bash
git init
git add .
git commit -m "Customer support ticket classification project"
git branch -M main
git remote add origin https://github.com/<your-username>/customer-support-classifier.git
git push -u origin main
```
Make sure the `model/` folder (with the .pkl files) is pushed, because the app needs it.

### Step 6: Deploy on Streamlit Community Cloud (free)
1. Go to https://share.streamlit.io and sign in with GitHub
2. Click **Create app** → choose your repository, branch `main`, main file `app.py`
   Open **Advanced settings** and choose **Python 3.12** (the version used for training)
3. Click **Deploy**. After a few minutes you get a link like
   `https://<your-app-name>.streamlit.app` — this is your deployed application link.

---

## Preprocessing techniques (explain these in the presentation)
| Technique | Why it is used |
|---|---|
| Lowercasing | "Market" and "market" are treated as one word |
| Removing placeholders like `{{Order Number}}` | The dataset uses them in place of real values; they are not real words |
| Removing URLs, emails, numbers, punctuation | They add noise, not meaning |
| Tokenization | Splits text into individual words |
| Stopword removal (keeping "not", "no", "nor") | Removes common words ("the", "is", "my") but keeps negations, because "not received" matters |
| Removing short words (≤2 letters) | Removes leftover fragments |
| Lemmatization | Reduces words to base form ("companies" → "company") so related words count together |

## Text representation: TF-IDF
TF-IDF gives each word a weight: high if the word is frequent in a document
but rare across all documents. Words like "refund" or "invoice" get high weight
because they identify a category. We use unigrams + bigrams (e.g. "cancel order"),
a maximum of 5,000 features, and `min_df=2` to ignore very rare words.
The vectorizer is fitted **only on training data** to avoid data leakage.

## Models
- **Multinomial Naive Bayes:** probabilistic model based on word frequencies; fast and strong baseline for text.
- **Logistic Regression:** linear model that learns a weight for each word per class; gives probabilities.
- **Linear SVM:** finds the best separating boundary between classes; very strong for high-dimensional text.
  Wrapped in `CalibratedClassifierCV` so it can also give probability scores.

## Evaluation metrics
- **Accuracy:** % of all predictions that are correct
- **Precision:** of messages predicted as class X, how many really are X
- **Recall:** of real class X messages, how many the model found
- **F1-score:** balance of precision and recall (macro average across 11 classes, so small classes count equally)
- **Confusion Matrix:** shows which classes get confused with each other

## Results
Test set: 4,927 messages (20%). Precision, recall and F1 are macro averages.
Dataset after cleaning: 24,635 messages (2,237 duplicate rows removed, no missing values).

| Model | Accuracy | Precision | Recall | F1-score |
|---|---|---|---|---|
| Linear SVM | 0.9955 | 0.9970 | 0.9945 | 0.9957 |
| Multinomial Naive Bayes | 0.9951 | 0.9961 | 0.9947 | 0.9954 |
| Logistic Regression | 0.9947 | 0.9962 | 0.9938 | 0.9950 |

**Best model:** Linear SVM (highest F1-score). Confusion matrices are in `results/`.

## Links
- Dataset: https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset
- GitHub repository: ______
- Deployed app: ______
