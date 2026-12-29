
import pandas as pd
import joblib

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report

# Load EMAIL dataset
df = pd.read_csv("cleaned_email_dataset.csv")

print("LABEL COUNTS:")
print(df["label"].value_counts())

print("\nUNIQUE LABELS:")
print(df["label"].unique())

# Clean dataset
df = df.dropna(subset=["label", "cleaned_email"])
df["cleaned_email"] = df["cleaned_email"].astype(str)

# Input and output
X = df["cleaned_email"]
y = df["label"].str.strip().str.lower().map({
    "ham": 0,
    "spam": 1
})

# Split dataset
X_train_text, X_test_text, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# TF-IDF
vectorizer = TfidfVectorizer(
    max_features=5000,
    stop_words="english"
)

X_train = vectorizer.fit_transform(X_train_text)
X_test = vectorizer.transform(X_test_text)

# Random Forest
rf_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

rf_model.fit(X_train, y_train)
rf_predictions = rf_model.predict(X_test)

# Naive Bayes
nb_model = MultinomialNB()

nb_model.fit(X_train, y_train)
nb_predictions = nb_model.predict(X_test)

# Evaluation
print("\nEMAIL RANDOM FOREST RESULTS")
print("Accuracy:", accuracy_score(y_test, rf_predictions))
print(classification_report(y_test, rf_predictions))

print("\nEMAIL NAIVE BAYES RESULTS")
print("Accuracy:", accuracy_score(y_test, nb_predictions))
print(classification_report(y_test, nb_predictions))

# Save EMAIL models
joblib.dump(rf_model, "random_forest_email_model.pkl")
joblib.dump(nb_model, "naive_bayes_email_model.pkl")
joblib.dump(vectorizer, "email_vectorizer.pkl")

print("\nEMAIL MODELS TRAINED AND SAVED SUCCESSFULLY!")
