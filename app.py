
from flask import Flask, render_template, request
import joblib
import re

app = Flask(__name__)
def clean_text(text):
    text = str(text)
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

# Load SMS models
sms_rf_model = joblib.load("random_forest_sms_model.pkl")
sms_nb_model = joblib.load("naive_bayes_sms_model.pkl")
sms_vectorizer = joblib.load("sms_vectorizer.pkl")

# Load Email models
email_rf_model = joblib.load("random_forest_email_model.pkl")
email_nb_model = joblib.load("naive_bayes_email_model.pkl")
email_vectorizer = joblib.load("email_vectorizer.pkl")


# Convert predictions into HAM or SPAM
def get_label(value):

    value = str(value).strip().lower()

    if value in ["1", "spam"]:
        return "SPAM"

    elif value in ["0", "ham"]:
        return "HAM"

    else:
        raise ValueError("Unknown prediction label: " + value)


# Home page
@app.route("/", methods=["GET", "POST"])
def home():

    prediction = None
    message = ""
    message_type = "sms"

    if request.method == "POST":

        message = request.form.get("message", "")
        message_type = request.form.get("message_type", "sms")

        if message.strip():

            # Select SMS models
            if message_type == "sms":

                vectorizer = sms_vectorizer
                rf_model = sms_rf_model
                nb_model = sms_nb_model

            # Select Email models
            elif message_type == "email":

                vectorizer = email_vectorizer
                rf_model = email_rf_model
                nb_model = email_nb_model

            else:
                return "Invalid message type", 400

            # Convert message into numerical features
            cleaned_message = clean_text(message)

            message_vector = vectorizer.transform([cleaned_message])

            # Random Forest prediction
            rf_prediction = rf_model.predict(message_vector)[0]

            # Naive Bayes prediction
            nb_prediction = nb_model.predict(message_vector)[0]

            # Display predictions
            prediction = {
                "Random Forest": get_label(rf_prediction),
                "Naive Bayes": get_label(nb_prediction)
            }

    return render_template(
        "index.html",
        prediction=prediction,
        message=message,
        message_type=message_type
    )


if __name__ == "__main__":
    app.run(debug=True)
