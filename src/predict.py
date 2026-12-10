import joblib
from pathlib import Path

from text_preprocessing import clean_text

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "spam_classifier.pkl"
VECTORIZER_PATH = BASE_DIR / "models" / "tfidf_vectorizer.pkl"


def load_model():

    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)

    return model, vectorizer


def predict_email(email_text):

    if not isinstance(email_text, str) or not email_text.strip():
        return {
            "prediction": "Invalid Input",
            "message": "Please enter some email content."
        }

    model, vectorizer = load_model()

    cleaned_email = clean_text(email_text)

    if not cleaned_email:
        return {
            "prediction": "Invalid Input",
            "message": "The email does not contain usable text."
        }

    email_features = vectorizer.transform([cleaned_email])

    prediction = model.predict(email_features)[0]

    if prediction == 1:

        return {
            "prediction": "Spam",
            "message": "This email is classified as spam."
        }

    return {
        "prediction": "Not Spam",
        "message": "This email appears to be legitimate."
    }


if __name__ == "__main__":

    sample_email = """
    Congratulations! You have won a free gift.
    Click here to claim your prize immediately.
    """

    result = predict_email(sample_email)

    print("\nEMAIL CLASSIFICATION RESULT")
    print("=" * 40)
    print("Prediction:", result["prediction"])
    print("Message:", result["message"])