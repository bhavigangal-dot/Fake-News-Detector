import pandas as pd
import pickle
import re

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.naive_bayes import MultinomialNB

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# 1. TEXT CLEANING
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'<.*?>', '', text)
    text = re.sub(r'http\S+|www\S+', '', text)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

# 2. LOAD DATASET
data = pd.read_csv("dataset/processed_news.csv")

data["title"] = data["title"].fillna("")
data["text"] = data["text"].fillna("")

# Combine title and article
data["content"] = (
    data["title"] + " " + data["text"]
).apply(clean_text)

# Remove empty articles
data = data[data["content"] != ""]

# Remove duplicate articles
print("Duplicates before removal:", data.duplicated(
    subset=["content"]
).sum())

data = data.drop_duplicates(
    subset=["content"],
    keep="first"
).reset_index(drop=True)

print("Dataset shape:", data.shape)

# 3. CHECK LABELS
print("\nLabel distribution:")
print(data["label"].value_counts())

print("\nFAKE NEWS EXAMPLES (Label 0):")
print(data[data["label"] == 0]["title"].head(5).to_string(index=False))

print("\nREAL NEWS EXAMPLES (Label 1):")
print(data[data["label"] == 1]["title"].head(5).to_string(index=False))

# 4. SEPARATE FEATURES AND LABELS
X = data["content"]
y = data["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# 5. TF-IDF VECTORIZATION
tfidf = TfidfVectorizer(
    stop_words="english",
    max_features=10000,
    ngram_range=(1, 2),
    min_df=2,
    max_df=0.95
)

X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)

# 6. INITIALIZE MODELS
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Naive Bayes": MultinomialNB(),
    "SGD Classifier": SGDClassifier(
        loss="hinge",
        max_iter=1000,
        random_state=42
    )
}

# 7. TRAIN AND EVALUATE MODELS
results = {}

for name, model in models.items():

    print("\n================================")
    print("MODEL:", name)
    print("================================")

    model.fit(X_train_tfidf, y_train)

    predictions = model.predict(X_test_tfidf)

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(
        y_test, predictions, zero_division=0
    )
    recall = recall_score(
        y_test, predictions, zero_division=0
    )
    f1 = f1_score(
        y_test, predictions, zero_division=0
    )

    results[name] = accuracy

    print("Accuracy:", round(accuracy * 100, 2), "%")
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1 Score:", round(f1, 4))

    print("\nClassification Report:")
    print(classification_report(
        y_test, predictions, zero_division=0
    ))

    print("Confusion Matrix:")
    print(confusion_matrix(y_test, predictions))

# 8. SELECT BEST MODEL
best_model_name = max(results, key=results.get)
best_model = models[best_model_name]

print("\n================================")
print("BEST MODEL:", best_model_name)
print("BEST ACCURACY:", round(results[best_model_name] * 100, 2), "%")
print("================================")

# 9. SAVE MODEL AND VECTORIZER
with open("fake_news_model.pkl", "wb") as file:
    pickle.dump(best_model, file)

with open("tfidf_vectorizer.pkl", "wb") as file:
    pickle.dump(tfidf, file)

print("\nModel saved successfully!")
print("Vectorizer saved successfully!")
