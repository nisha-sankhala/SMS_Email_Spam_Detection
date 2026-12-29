
import os
import pandas as pd

emails = []
labels = []

# Load ham emails
for filename in os.listdir("dataset/ham"):
    filepath = os.path.join("dataset/ham", filename)

    if os.path.isfile(filepath):
        with open(filepath, "r", encoding="latin-1") as file:
            emails.append(file.read())
            labels.append("ham")

# Load spam emails
for filename in os.listdir("dataset/spam"):
    filepath = os.path.join("dataset/spam", filename)

    if os.path.isfile(filepath):
        with open(filepath, "r", encoding="latin-1") as file:
            emails.append(file.read())
            labels.append("spam")

# Create DataFrame
df = pd.DataFrame({
    "email": emails,
    "label": labels
})

# Save dataset
df.to_csv("email_dataset.csv", index=False)

print("Dataset loaded successfully!")
print(df.head())
print("\nDataset shape:", df.shape)
print("\nEmail category counts:")
print(df["label"].value_counts())
# 