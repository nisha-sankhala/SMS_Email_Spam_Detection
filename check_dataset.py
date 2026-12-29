import pandas as pd

# Load SMS dataset
df = pd.read_csv(
    "dataset/SMSSpamCollection",
    sep="\t",
    header=None,
    names=["label", "message"]
)

# Display first 5 messages
print("First 5 Messages:")
print(df.head())

# Dataset information
print("\nDataset Shape:")
print(df.shape)

# Check spam and ham count
print("\nMessage Distribution:")
print(df["label"].value_counts())

# Check missing values
print("\nMissing Values:")
print(df.isnull().sum())