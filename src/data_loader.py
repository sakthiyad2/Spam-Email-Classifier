import pandas as pd
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent

TRAIN_PATH = BASE_DIR / "dataset" / "raw" / "train.parquet"
TEST_PATH = BASE_DIR / "dataset" / "raw" / "test.parquet"


def load_datasets():

    if not TRAIN_PATH.exists():
        raise FileNotFoundError(
            f"Training dataset not found: {TRAIN_PATH}"
        )

    if not TEST_PATH.exists():
        raise FileNotFoundError(
            f"Testing dataset not found: {TEST_PATH}"
        )

    train_data = pd.read_parquet(TRAIN_PATH)
    test_data = pd.read_parquet(TEST_PATH)

    print("\nTRAIN DATASET")
    print("-" * 50)
    print(train_data.head())
    print("\nTraining shape:", train_data.shape)

    print("\nTEST DATASET")
    print("-" * 50)
    print(test_data.head())
    print("\nTesting shape:", test_data.shape)

    return train_data, test_data


def inspect_dataset(data):

    print("\nDATASET INFORMATION")
    print("-" * 50)

    print("\nColumn names:")
    print(data.columns.tolist())

    print("\nData types:")
    print(data.dtypes)

    print("\nMissing values:")
    print(data.isnull().sum())

    print("\nDuplicate records:")
    print(data.duplicated().sum())

    print("\nDataset description:")
    print(data.describe(include="all"))


if __name__ == "__main__":

    train_data, test_data = load_datasets()

    inspect_dataset(train_data)

    print("\nTEST DATASET INFORMATION")
    inspect_dataset(test_data)