import pandas as pd
from pathlib import Path

from text_preprocessing import clean_text


BASE_DIR = Path(__file__).resolve().parent.parent

RAW_DIR = BASE_DIR / "dataset" / "raw"
PROCESSED_DIR = BASE_DIR / "dataset" / "processed"

TRAIN_PATH = RAW_DIR / "train.parquet"
TEST_PATH = RAW_DIR / "test.parquet"


def load_data():

    train_data = pd.read_parquet(TRAIN_PATH)
    test_data = pd.read_parquet(TEST_PATH)

    return train_data, test_data


def preprocess_data(train_data, test_data):

    required_columns = {"text", "label"}

    for name, data in [
        ("Training", train_data),
        ("Testing", test_data)
    ]:

        if not required_columns.issubset(data.columns):
            raise ValueError(
                f"{name} dataset must contain text and label columns."
            )

    train_data = train_data[["text", "label"]].copy()
    test_data = test_data[["text", "label"]].copy()

    train_data["text"] = train_data["text"].astype(str)
    test_data["text"] = test_data["text"].astype(str)

    train_data["label"] = train_data["label"].str.lower().str.strip()
    test_data["label"] = test_data["label"].str.lower().str.strip()

    valid_labels = {"spam", "not_spam"}

    train_data = train_data[
        train_data["label"].isin(valid_labels)
    ].copy()

    test_data = test_data[
        test_data["label"].isin(valid_labels)
    ].copy()

    train_data = train_data.dropna(
        subset=["text", "label"]
    )

    test_data = test_data.dropna(
        subset=["text", "label"]
    )

    train_data["cleaned_text"] = train_data["text"].apply(clean_text)
    test_data["cleaned_text"] = test_data["text"].apply(clean_text)

    train_data = train_data[
        train_data["cleaned_text"] != ""
    ].copy()

    test_data = test_data[
        test_data["cleaned_text"] != ""
    ].copy()

    train_data = train_data.drop_duplicates(
        subset=["cleaned_text"]
    )

    test_data = test_data.drop_duplicates(
        subset=["cleaned_text"]
    )

    test_texts = set(test_data["cleaned_text"])

    train_data = train_data[
        ~train_data["cleaned_text"].isin(test_texts)
    ].copy()

    train_data.reset_index(drop=True, inplace=True)
    test_data.reset_index(drop=True, inplace=True)

    train_data["split"] = "train"
    test_data["split"] = "test"

    return train_data, test_data


def save_processed_data(train_data, test_data):

    PROCESSED_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    combined_data = pd.concat(
        [train_data, test_data],
        ignore_index=True
    )

    combined_data.to_csv(
        PROCESSED_DIR / "cleaned_emails.csv",
        index=False
    )

    train_data.to_csv(
        PROCESSED_DIR / "train_data.csv",
        index=False
    )

    test_data.to_csv(
        PROCESSED_DIR / "test_data.csv",
        index=False
    )

    print("\nProcessed datasets saved successfully!")


def main():

    print("Loading datasets...")

    train_data, test_data = load_data()

    print("\nOriginal training records:", len(train_data))
    print("Original testing records:", len(test_data))

    train_data, test_data = preprocess_data(
        train_data,
        test_data
    )

    print("\nAFTER PREPROCESSING")
    print("-" * 50)

    print("Training records:", len(train_data))
    print("Testing records:", len(test_data))

    print("\nTraining label distribution:")
    print(train_data["label"].value_counts())

    print("\nTesting label distribution:")
    print(test_data["label"].value_counts())

    save_processed_data(
        train_data,
        test_data
    )

    print("\nData preprocessing completed successfully!")


if __name__ == "__main__":
    main()