import pandas as pd
import joblib

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "dataset" / "processed"
MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"

TRAIN_PATH = DATA_DIR / "train_data.csv"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


def load_data():

    print("Loading training dataset...")

    data = pd.read_csv(TRAIN_PATH)

    data = data.dropna(subset=["cleaned_text", "label"])

    data["cleaned_text"] = data["cleaned_text"].astype(str)

    data["label"] = data["label"].map({
        "not_spam": 0,
        "spam": 1
    })

    data = data.dropna(subset=["label"])

    X = data["cleaned_text"]
    y = data["label"].astype(int)

    return X, y


def extract_features(X_train, X_validation):

    print("\nExtracting TF-IDF features...")

    vectorizer = TfidfVectorizer(
        max_features=10000,
        ngram_range=(1, 2),
        stop_words="english",
        min_df=2,
        max_df=0.95,
        sublinear_tf=True
    )

    X_train_features = vectorizer.fit_transform(X_train)

    X_validation_features = vectorizer.transform(X_validation)

    print("Training feature shape:", X_train_features.shape)

    print("Validation feature shape:", X_validation_features.shape)

    print("Vocabulary size:", len(vectorizer.vocabulary_))

    return X_train_features, X_validation_features, vectorizer


def train_models(X_train, X_validation, y_train, y_validation):

    models = {

        "Multinomial Naive Bayes": MultinomialNB(),

        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=42
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=30,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        ),

        "Linear SVM": LinearSVC(
            class_weight="balanced",
            random_state=42
        )

    }

    results = []

    trained_models = {}

    for name, model in models.items():

        print(f"\nTraining {name}...")

        model.fit(X_train, y_train)

        predictions = model.predict(X_validation)

        accuracy = accuracy_score(y_validation, predictions)

        precision = precision_score(
            y_validation,
            predictions,
            zero_division=0
        )

        recall = recall_score(
            y_validation,
            predictions,
            zero_division=0
        )

        f1 = f1_score(
            y_validation,
            predictions,
            zero_division=0
        )

        results.append({

            "Model": name,

            "Accuracy": accuracy,

            "Precision": precision,

            "Recall": recall,

            "F1 Score": f1

        })

        trained_models[name] = model

        print(f"Accuracy: {accuracy:.4f}")

        print(f"Precision: {precision:.4f}")

        print(f"Recall: {recall:.4f}")

        print(f"F1 Score: {f1:.4f}")

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        by="F1 Score",
        ascending=False
    )

    return results_df, trained_models


def retrain_best_model(
    best_model_name,
    trained_models,
    X,
    y
):

    print("\nRetraining selected model using full training dataset...")

    vectorizer = TfidfVectorizer(
        max_features=10000,
        ngram_range=(1, 2),
        stop_words="english",
        min_df=2,
        max_df=0.95,
        sublinear_tf=True
    )

    X_features = vectorizer.fit_transform(X)

    best_model = trained_models[best_model_name]

    best_model.fit(X_features, y)

    joblib.dump(
        best_model,
        MODEL_DIR / "spam_classifier.pkl"
    )

    joblib.dump(
        vectorizer,
        MODEL_DIR / "tfidf_vectorizer.pkl"
    )

    print("\nFinal model and vectorizer saved successfully!")


def main():

    X, y = load_data()

    print("\nDATASET INFORMATION")

    print("-" * 50)

    print("Total records:", len(X))

    print("\nClass distribution:")

    print(y.value_counts())

    print("\nSplitting training data into training and validation sets...")

    X_train, X_validation, y_train, y_validation = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    print("\nTraining records:", len(X_train))

    print("Validation records:", len(X_validation))

    X_train_features, X_validation_features, vectorizer = extract_features(
        X_train,
        X_validation
    )

    print("\nTraining machine learning models...")

    results, trained_models = train_models(
        X_train_features,
        X_validation_features,
        y_train,
        y_validation
    )

    print("\nVALIDATION MODEL COMPARISON")

    print("=" * 70)

    print(results.to_string(index=False))

    best_model_name = results.iloc[0]["Model"]

    print("\nSELECTED MODEL:", best_model_name)

    print("\nSaving validation comparison...")

    results.to_csv(
        REPORT_DIR / "model_performance.csv",
        index=False
    )

    retrain_best_model(
        best_model_name,
        trained_models,
        X,
        y
    )

    joblib.dump(
        results,
        MODEL_DIR / "model_comparison.pkl"
    )

    print("\nMODEL TRAINING COMPLETED SUCCESSFULLY!")

    print("\nGenerated files:")

    print("1. models/spam_classifier.pkl")

    print("2. models/tfidf_vectorizer.pkl")

    print("3. models/model_comparison.pkl")

    print("4. reports/model_performance.csv")


if __name__ == "__main__":

    main()