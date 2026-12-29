import pandas as pd
import re

# Load dataset
df = pd.read_csv(
    "dataset/SMSSpamCollection",
    sep="\t",
    header=None,
    names=["label", "message"]
)

# Convert labels
df["label"] = df["label"].map({
    "ham": 0,
    "spam": 1
})

# Clean messages
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

df["cleaned_message"] = df["message"].apply(clean_text)

# Save cleaned dataset
df.to_csv("dataset/cleaned_sms.csv", index=False)

print("Preprocessing completed!")
print(df.head())
print("\nCleaned dataset saved successfully!")