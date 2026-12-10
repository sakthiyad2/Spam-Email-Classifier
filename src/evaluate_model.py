import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "dataset" / "processed"
REPORT_DIR = BASE_DIR / "reports"
FIGURES_DIR = REPORT_DIR / "figures"

MODEL_PATH = MODEL_DIR / "spam_classifier.pkl"
VECTORIZER_PATH = MODEL_DIR / "tfidf_vectorizer.pkl"
TEST_PATH = DATA_DIR / "test_data.csv"

FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def load_resources():
    print("Loading saved model...")
    model = joblib.load(MODEL_PATH)

    print("Loading TF-IDF vectorizer...")
    vectorizer = joblib.load(VECTORIZER_PATH)

    print("Loading testing dataset...")
    test_data = pd.read_csv(TEST_PATH)

    return model, vectorizer, test_data


def evaluate_model(model, vectorizer, test_data):

    X_test = vectorizer.transform(
        test_data["cleaned_text"].fillna("")
    )

    y_test = test_data["label"].map({
        "not_spam": 0,
        "spam": 1
    })

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(y_test, predictions, zero_division=0)
    recall = recall_score(y_test, predictions, zero_division=0)
    f1 = f1_score(y_test, predictions, zero_division=0)

    print("\nMODEL EVALUATION RESULTS")
    print("=" * 50)

    print(f"Accuracy  : {accuracy:.4f}")
    print(f"Precision : {precision:.4f}")
    print(f"Recall    : {recall:.4f}")
    print(f"F1 Score  : {f1:.4f}")

    report = classification_report(
        y_test,
        predictions,
        target_names=["Not Spam", "Spam"],
        zero_division=0
    )

    print("\nCLASSIFICATION REPORT")
    print("-" * 50)
    print(report)

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    with open(
        REPORT_DIR / "classification_report.txt",
        "w",
        encoding="utf-8"
    ) as file:
        file.write("SPAM EMAIL CLASSIFIER - EVALUATION REPORT\n")
        file.write("=" * 50 + "\n\n")
        file.write(f"Accuracy: {accuracy:.4f}\n")
        file.write(f"Precision: {precision:.4f}\n")
        file.write(f"Recall: {recall:.4f}\n")
        file.write(f"F1 Score: {f1:.4f}\n\n")
        file.write(report)

    return y_test, predictions


def generate_confusion_matrix(y_test, predictions):

    cm = confusion_matrix(y_test, predictions)

    plt.figure(figsize=(8, 6))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Not Spam", "Spam"],
        yticklabels=["Not Spam", "Spam"],
        annot_kws={"size": 14}
    )

    plt.title("Spam Email Classifier - Confusion Matrix",
              fontsize=15, fontweight="bold")

    plt.xlabel("Predicted Label")
    plt.ylabel("Actual Label")

    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / "confusion_matrix.png",
        dpi=300
    )

    plt.close()

    print("\nConfusion matrix saved successfully!")


def generate_model_comparison():

    results_path = REPORT_DIR / "model_performance.csv"

    if not results_path.exists():
        print("Model comparison file not found.")
        return

    results = pd.read_csv(results_path)

    metrics = ["Accuracy", "Precision", "Recall", "F1 Score"]

    comparison = results.melt(
        id_vars="Model",
        value_vars=metrics,
        var_name="Metric",
        value_name="Score"
    )

    plt.figure(figsize=(12, 7))

    sns.barplot(
        data=comparison,
        x="Model",
        y="Score",
        hue="Metric"
    )

    plt.title(
        "Machine Learning Model Performance Comparison",
        fontsize=15,
        fontweight="bold"
    )

    plt.xlabel("Machine Learning Models")
    plt.ylabel("Performance Score")

    plt.ylim(0, 1.05)
    plt.xticks(rotation=15)
    plt.legend(title="Evaluation Metrics")

    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / "model_comparison.png",
        dpi=300
    )

    plt.close()

    print("Model comparison chart saved successfully!")


def main():

    model, vectorizer, test_data = load_resources()

    y_test, predictions = evaluate_model(
        model,
        vectorizer,
        test_data
    )

    generate_confusion_matrix(y_test, predictions)

    generate_model_comparison()

    print("\nEvaluation completed successfully!")

    print("\nGenerated files:")
    print("1. reports/classification_report.txt")
    print("2. reports/figures/confusion_matrix.png")
    print("3. reports/figures/model_comparison.png")


if __name__ == "__main__":
    main()