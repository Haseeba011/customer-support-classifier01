"""
train_model.py
NLP Semester Project - Customer Support Ticket Classification (Bitext, 11 classes)

Run:  python train_model.py
Output:
  model/best_model.pkl, model/tfidf_vectorizer.pkl
  results/class_distribution.png, results/confusion_matrix_<model>.png
  results/model_comparison.csv, results/classification_reports.txt
"""
import os
import joblib
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, classification_report)

from preprocessing import clean_text

# ------------------------------------------------------------------
# STEP 1: Load dataset
# Source: https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset
# Download the CSV from that page (Files and versions tab) and put it in the data/ folder.
# ------------------------------------------------------------------
import glob

os.makedirs("data", exist_ok=True)
os.makedirs("model", exist_ok=True)
os.makedirs("results", exist_ok=True)

csv_files = glob.glob("data/*.csv")
if not csv_files:
    raise FileNotFoundError(
        "No CSV found in data/. Download the Bitext dataset CSV and place it in the data/ folder.")
df = pd.read_csv(csv_files[0])
print("Loaded:", csv_files[0])

TEXT_COL = "instruction"   # input: the customer's message
TARGET_COL = "category"    # target: ticket category (11 classes)
df = df[[TEXT_COL, TARGET_COL]]   # keep only the columns we need

# ------------------------------------------------------------------
# STEP 2: Dataset information and class distribution
# ------------------------------------------------------------------
print("=" * 60, "\nDATASET INFORMATION\n" + "=" * 60)
print("Shape:", df.shape)
df.info()
print("\nFirst 5 rows:\n", df.head())
print("\nClass distribution:\n", df[TARGET_COL].value_counts())

plt.figure(figsize=(11, 5))
sns.countplot(x=TARGET_COL, data=df, order=df[TARGET_COL].value_counts().index)
plt.title("Class Distribution")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.savefig("results/class_distribution.png", dpi=150)
plt.close()

# ------------------------------------------------------------------
# STEP 3: Missing values and duplicates
# ------------------------------------------------------------------
print("\nMissing values per column:\n", df.isnull().sum())
print("Duplicate rows:", df.duplicated().sum())

df = df.dropna(subset=[TEXT_COL, TARGET_COL])
df = df.drop_duplicates(subset=[TEXT_COL, TARGET_COL]).reset_index(drop=True)
print("Shape after removing missing values and duplicates:", df.shape)

# ------------------------------------------------------------------
# STEP 4: Text cleaning and preprocessing
# ------------------------------------------------------------------
print("\nCleaning text... (this can take a minute)")
df["clean_text"] = df[TEXT_COL].apply(clean_text)
for i in range(3):
    print("\nBEFORE:", df[TEXT_COL].iloc[i])
    print("AFTER: ", df["clean_text"].iloc[i])
df = df[df["clean_text"].str.strip() != ""]   # drop rows that became empty

# ------------------------------------------------------------------
# STEP 5: Train/test split (80/20, stratified so every class is balanced)
# ------------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    df["clean_text"], df[TARGET_COL],
    test_size=0.2, random_state=42, stratify=df[TARGET_COL])
print(f"\nTrain size: {len(X_train)}, Test size: {len(X_test)}")

# ------------------------------------------------------------------
# STEP 6: Text representation - TF-IDF (unigrams + bigrams)
# ------------------------------------------------------------------
vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2), min_df=2)
X_train_vec = vectorizer.fit_transform(X_train)   # fit ONLY on training data
X_test_vec = vectorizer.transform(X_test)
print("TF-IDF matrix shape:", X_train_vec.shape)

# ------------------------------------------------------------------
# STEP 7: Train models
# LinearSVC is wrapped in CalibratedClassifierCV so it can give probabilities.
# ------------------------------------------------------------------
models = {
    "Multinomial Naive Bayes": MultinomialNB(alpha=0.1),
    "Logistic Regression": LogisticRegression(max_iter=1000, C=10),
    "Linear SVM": CalibratedClassifierCV(LinearSVC(C=1.0), cv=5),
}

# ------------------------------------------------------------------
# STEP 8: Evaluate models
# ------------------------------------------------------------------
results, reports = [], []
labels = sorted(df[TARGET_COL].unique())

for name, model in models.items():
    model.fit(X_train_vec, y_train)
    y_pred = model.predict(X_test_vec)

    results.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, average="macro"),
        "Recall": recall_score(y_test, y_pred, average="macro"),
        "F1-score": f1_score(y_test, y_pred, average="macro"),
    })

    report = classification_report(y_test, y_pred, digits=4)
    reports.append(f"===== {name} =====\n{report}\n")
    print(f"\n===== {name} =====\n{report}")

    cm = confusion_matrix(y_test, y_pred, labels=labels)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=labels, yticklabels=labels)
    plt.title(f"Confusion Matrix - {name}")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    fname = name.lower().replace(" ", "_")
    plt.savefig(f"results/confusion_matrix_{fname}.png", dpi=150)
    plt.close()

# ------------------------------------------------------------------
# STEP 9: Compare and select best model (by macro F1-score)
# ------------------------------------------------------------------
results_df = pd.DataFrame(results).sort_values("F1-score", ascending=False)
results_df.to_csv("results/model_comparison.csv", index=False)
with open("results/classification_reports.txt", "w") as f:
    f.writelines(reports)

print("\n" + "=" * 60, "\nMODEL COMPARISON\n" + "=" * 60)
print(results_df.round(4).to_string(index=False))

results_df.set_index("Model")[["Accuracy", "Precision", "Recall", "F1-score"]].plot(
    kind="bar", figsize=(9, 5), ylim=(0.9, 1.0))
plt.title("Model Comparison")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("results/model_comparison.png", dpi=150)
plt.close()

best_name = results_df.iloc[0]["Model"]
best_model = models[best_name]
print(f"\nBest model: {best_name}")

# ------------------------------------------------------------------
# STEP 10: Save model and vectorizer
# ------------------------------------------------------------------
joblib.dump(best_model, "model/best_model.pkl")
joblib.dump(vectorizer, "model/tfidf_vectorizer.pkl")
joblib.dump(best_name, "model/best_model_name.pkl")
print("Saved: model/best_model.pkl and model/tfidf_vectorizer.pkl")
