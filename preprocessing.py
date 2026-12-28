import pandas as pd

# Load datasets
fake = pd.read_csv("dataset/Fake.csv")
real = pd.read_csv("dataset/True.csv")

# Assign labels
fake["label"] = 0
real["label"] = 1

# Combine both datasets
data = pd.concat([fake, real], ignore_index=True)

# Remove unnecessary columns
data = data.drop(columns=["subject", "date"])

# Remove source name Reuters from article text
data["text"] = data["text"].str.replace(
    r"\bReuters\b",
    "",
    case=False,
    regex=True
)

# Remove missing values
data = data.dropna()

# Remove duplicate articles
data = data.drop_duplicates()

# Shuffle the dataset
data = data.sample(frac=1, random_state=42).reset_index(drop=True)

# Display results
print("Dataset after preprocessing:")
print(data.head())

print("\nTotal records:", len(data))
print("\nMissing values:")
print(data.isnull().sum())

print("\nLabel distribution:")
print(data["label"].value_counts())

# Save cleaned dataset
data.to_csv("dataset/cleaned_news.csv", index=False)

print("\nCleaned dataset saved successfully!")
