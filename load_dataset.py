
import os
import pandas as pd

emails = []
labels = []

# Function to load emails
def load_emails(folder, label):

    for root, dirs, files in os.walk(folder):

        for filename in files:

            filepath = os.path.join(root, filename)

            try:
                with open(filepath, "r", encoding="latin-1") as file:
                    emails.append(file.read())
                    labels.append(label)

            except Exception as e:
                print("Error reading:", filename, e)


# Load ham emails
print("Loading ham emails...")
load_emails("dataset/email_corpus/ham", "ham")

# Load spam emails
print("Loading spam emails...")
load_emails("dataset/email_corpus/spam", "spam")

# Create dataset
df = pd.DataFrame({
    "email": emails,
    "label": labels
})

# Save dataset
df.to_csv("email_dataset.csv", index=False)

print("\nEmail dataset loaded successfully!")
print("Dataset shape:", df.shape)

print("\nCategory counts:")
print(df["label"].value_counts())

print("\nFirst five emails:")
print(df.head())
