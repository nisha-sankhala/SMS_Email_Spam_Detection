
import pandas as pd
import re

# Load dataset
df = pd.read_csv("email_dataset.csv")

# Clean email text
def clean_text(text):
    text = str(text)
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

# Apply cleaning
df["cleaned_email"] = df["email"].apply(clean_text)

# Save cleaned dataset
df.to_csv("cleaned_email_dataset.csv", index=False)

print("Email preprocessing completed!")
print("Dataset shape:", df.shape)
print("\nSample cleaned email:")
print(df["cleaned_email"].iloc[0])
