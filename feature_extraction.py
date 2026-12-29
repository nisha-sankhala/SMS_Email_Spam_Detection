
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

# Load cleaned dataset
df = pd.read_csv("cleaned_email_dataset.csv")

# Separate emails and labels
X = df["cleaned_email"]
y = df["label"]

# Apply TF-IDF
vectorizer = TfidfVectorizer(
    max_features=5000,
    stop_words="english"
)

X_features = vectorizer.fit_transform(X)

print("Feature extraction completed!")
print("Feature matrix shape:", X_features.shape)
print("Number of features:", len(vectorizer.get_feature_names_out()))
