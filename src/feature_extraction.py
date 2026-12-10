import pandas as pd
import joblib

from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer


BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "dataset" / "processed"
MODEL_DIR = BASE_DIR / "models"

TRAIN_PATH = DATA_DIR / "train_data.csv"
TEST_PATH = DATA_DIR / "test_data.csv"

MODEL_DIR.mkdir(parents=True, exist_ok=True)


def load_data():

    train_data = pd.read_csv(TRAIN_PATH)
    test_data = pd.read_csv(TEST_PATH)

    return train_data, test_data


def extract_features(train_data, test_data):

    vectorizer = TfidfVectorizer(
        max_features=10000,
        ngram_range=(1, 2),
        stop_words="english",
        min_df=2,
        max_df=0.95,
        sublinear_tf=True
    )

    X_train = vectorizer.fit_transform(
        train_data["cleaned_text"].fillna("")
    )

    X_test = vectorizer.transform(
        test_data["cleaned_text"].fillna("")
    )

    y_train = train_data["label"].map({
        "not_spam": 0,
        "spam": 1
    })

    y_test = test_data["label"].map({
        "not_spam": 0,
        "spam": 1
    })

    return X_train, X_test, y_train, y_test, vectorizer


def save_vectorizer(vectorizer):

    joblib.dump(
        vectorizer,
        MODEL_DIR / "tfidf_vectorizer.pkl"
    )

    print("\nTF-IDF vectorizer saved successfully!")


def main():

    print("Loading processed datasets...")

    train_data, test_data = load_data()

    print("Training records:", len(train_data))
    print("Testing records:", len(test_data))

    print("\nExtracting TF-IDF features...")

    X_train, X_test, y_train, y_test, vectorizer = extract_features(
        train_data,
        test_data
    )

    print("\nFEATURE EXTRACTION RESULTS")
    print("-" * 50)

    print("Training feature shape:", X_train.shape)
    print("Testing feature shape:", X_test.shape)

    print("Training labels:", y_train.shape)
    print("Testing labels:", y_test.shape)

    print("Vocabulary size:", len(vectorizer.vocabulary_))

    save_vectorizer(vectorizer)

    print("\nTF-IDF feature extraction completed successfully!")


if __name__ == "__main__":
    main()