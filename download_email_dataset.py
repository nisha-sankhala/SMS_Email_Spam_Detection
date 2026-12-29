
import urllib.request
import tarfile
import os

# Create email dataset folder
os.makedirs("dataset/email_corpus", exist_ok=True)

datasets = {
    "ham": "https://spamassassin.apache.org/old/publiccorpus/20030228_easy_ham.tar.bz2",
    "spam": "https://spamassassin.apache.org/old/publiccorpus/20030228_spam.tar.bz2"
}

for label, url in datasets.items():

    filename = f"dataset/{label}.tar.bz2"

    print(f"Downloading {label} emails...")

    urllib.request.urlretrieve(url, filename)

    print(f"Extracting {label} emails...")

    with tarfile.open(filename, "r:bz2") as archive:
        archive.extractall(
            path=f"dataset/email_corpus/{label}",
            filter="data"
        )

    print(f"{label} dataset ready!")

print("\nEmail datasets downloaded successfully!")
