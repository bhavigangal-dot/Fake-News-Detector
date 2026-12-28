import re
import pandas as pd

# Function to clean news text
def clean_text(text):

    # Convert text to lowercase
    text = text.lower()

    # Remove HTML tags
    text = re.sub(r'<.*?>', '', text)

    # Remove URLs
    text = re.sub(r'http\S+|www\S+', '', text)

    # Remove special characters and punctuation
    text = re.sub(r'[^a-zA-Z\s]', '', text)

    # Remove extra spaces
    text = re.sub(r'\s+', ' ', text).strip()

    return text

# Load cleaned dataset
data = pd.read_csv("dataset/cleaned_news.csv")

# Apply text cleaning to title and text
data["title"] = data["title"].fillna("").apply(clean_text)
data["text"] = data["text"].fillna("").apply(clean_text)

# Display original and processed examples
print("PROCESSED NEWS DATA")
print("-------------------")

print("\nTitle:")
print(data["title"].iloc[0])

print("\nNews Article:")
print(data["text"].iloc[0][:500])

# Save processed dataset
data.to_csv("dataset/processed_news.csv", index=False)

print("\nText preprocessing completed!")
print("Processed dataset saved successfully!")