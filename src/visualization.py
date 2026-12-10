import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from collections import Counter


BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "dataset" / "processed" / "cleaned_emails.csv"

FIGURES_DIR = BASE_DIR / "reports" / "figures"

FIGURES_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")


def load_data():

    data = pd.read_csv(DATA_PATH)

    return data


def class_distribution(data):

    counts = data["label"].value_counts()

    plt.figure(figsize=(9, 6))

    ax = sns.barplot(
        x=counts.index,
        y=counts.values,
        hue=counts.index,
        palette=["#2563EB", "#F97316"],
        legend=False
    )

    plt.title(
        "Spam vs Legitimate Email Distribution",
        fontsize=16,
        fontweight="bold"
    )

    plt.xlabel("Email Category")
    plt.ylabel("Number of Emails")

    for container in ax.containers:
        ax.bar_label(container)

    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / "class_distribution.png",
        dpi=300
    )

    plt.close()


def email_length_distribution(data):

    data = data.copy()

    data["email_length"] = data["cleaned_text"].fillna("").str.split().str.len()

    plt.figure(figsize=(10, 6))

    sns.histplot(
        data=data,
        x="email_length",
        hue="label",
        bins=50,
        kde=True,
        element="step"
    )

    plt.title(
        "Email Length Distribution",
        fontsize=16,
        fontweight="bold"
    )

    plt.xlabel("Number of Words")
    plt.ylabel("Frequency")

    plt.xlim(0, data["email_length"].quantile(0.99))

    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / "email_length_distribution.png",
        dpi=300
    )

    plt.close()


def word_frequency(data):

    for category in ["spam", "not_spam"]:

        text = " ".join(
            data.loc[
                data["label"] == category,
                "cleaned_text"
            ].dropna()
        )

        words = Counter(text.split())

        common_words = words.most_common(20)

        if not common_words:
            continue

        words_df = pd.DataFrame(
            common_words,
            columns=["word", "frequency"]
        )

        plt.figure(figsize=(12, 7))

        sns.barplot(
            data=words_df,
            x="frequency",
            y="word",
            color="#2563EB"
        )

        plt.title(
            f"Top 20 Words in {category.upper()} Emails",
            fontsize=16,
            fontweight="bold"
        )

        plt.xlabel("Frequency")
        plt.ylabel("Words")

        plt.tight_layout()

        plt.savefig(
            FIGURES_DIR / f"word_frequency_{category}.png",
            dpi=300
        )

        plt.close()


def generate_wordcloud(data):

    from wordcloud import WordCloud

    for category in ["spam", "not_spam"]:

        text = " ".join(
            data.loc[
                data["label"] == category,
                "cleaned_text"
            ].dropna()
        )

        if not text.strip():
            continue

        wordcloud = WordCloud(
            width=1200,
            height=600,
            background_color="white",
            max_words=100,
            collocations=False
        ).generate(text)

        plt.figure(figsize=(12, 6))

        plt.imshow(
            wordcloud,
            interpolation="bilinear"
        )

        plt.axis("off")

        plt.title(
            f"{category.upper()} Email Word Cloud",
            fontsize=16,
            fontweight="bold"
        )

        plt.tight_layout()

        plt.savefig(
            FIGURES_DIR / f"wordcloud_{category}.png",
            dpi=300
        )

        plt.close()


def main():

    print("Loading processed dataset...")

    data = load_data()

    print("Dataset loaded:", data.shape)

    print("\nGenerating visualizations...")

    class_distribution(data)

    email_length_distribution(data)

    word_frequency(data)

    generate_wordcloud(data)

    print("\nAll visualizations generated successfully!")

    print("\nSaved inside:", FIGURES_DIR)


if __name__ == "__main__":
    main()