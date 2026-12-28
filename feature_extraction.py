import pandas as pd
import pickle

# Load processed dataset
data = pd.read_csv("dataset/processed_news.csv")

# Combine title and article text
data["content"] = data["title"] + " " + data["text"]

# Display combined content
print("Combined News Content:")
print(data["content"].iloc[0][:500])

print("\nDataset shape:", data.shape)
# Separate input and output
X = data["content"]
y = data["label"]

print("\nFeatures (X):")
print(X.head())

print("\nLabels (y):")
print(y.head())

with open("tfidf_vectorizer.pkl", "rb") as file:
    tfidf = pickle.load(file)

# Transform testing data
X_tfidf = tfidf.transform(X)
print("\nTF-IDF VECTORIZATION COMPLETED")

print("Training features:", X_tfidf.shape)

print("\nFirst 20 features:")
print(tfidf.get_feature_names_out()[:20])

print("\nFirst article TF-IDF values:")
print(X_tfidf[0].toarray())