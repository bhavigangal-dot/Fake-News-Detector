import pickle
import re

# Load trained model
with open("fake_news_model.pkl", "rb") as file:
    model = pickle.load(file)

# Load TF-IDF vectorizer
with open("tfidf_vectorizer.pkl", "rb") as file:
    tfidf = pickle.load(file)


def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'<.*?>', '', text)
    text = re.sub(r'http\S+|www\S+', '', text)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def predict_news(title, text):
    title = clean_text(title)
    text = clean_text(text)

    content = title + " " + text

    if not content.strip():
        return "Please enter valid news content."

    transformed_text = tfidf.transform([content])
    prediction = model.predict(transformed_text)[0]

    if prediction == 0:
        return "FAKE NEWS"

    return "REAL NEWS"


print("========== FAKE NEWS DETECTOR ==========")

title = input("\nEnter News Title: ")
text = input("\nEnter News Article: ")

result = predict_news(title, text)

print("\nPrediction:", result)
