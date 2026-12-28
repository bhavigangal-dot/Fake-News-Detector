import pandas as pd

# Load fake and real news datasets
fake = pd.read_csv("dataset/Fake.csv")
real = pd.read_csv("dataset/True.csv")

# Display dataset information
print("Fake News Dataset:")
print(fake.head())

print("\nReal News Dataset:")
print(real.head())

# Display dataset sizes
print("\nFake news records:", len(fake))
print("Real news records:", len(real))

# Display columns
print("\nColumns:")
print(fake.columns)
