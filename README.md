# Spam Email Classifier Using Machine Learning

<h1 align="center">SpamGuard</h1>

<h3 align="center">Intelligent Email Spam Detection System</h3>

<p align="center">
  A Machine Learning-based application that identifies spam and legitimate emails using Natural Language Processing (NLP) and supervised learning algorithms.
</p>

---

## 1. Project Overview

SpamGuard is a Machine Learning-based Spam Email Classification System developed to automatically identify whether an email message is **Spam** or **Not Spam**.

Email spam is a common problem that affects individuals and organizations through unwanted advertisements, fraudulent messages, phishing attempts, and potentially harmful content.

This project uses Natural Language Processing (NLP), TF-IDF feature extraction, and multiple Machine Learning algorithms to analyze email text and classify messages.

Four Machine Learning algorithms are trained and evaluated:

- Multinomial Naive Bayes
- Logistic Regression
- Random Forest Classifier
- Linear Support Vector Machine (Linear SVM)

After comparing their performance using standard evaluation metrics, Linear SVM was selected as the final classification model.

The project also includes an interactive web application developed using Streamlit, allowing users to enter email messages and check whether they are spam or legitimate.

## 2. Problem Statement

The increasing volume of unwanted and fraudulent emails creates security and productivity challenges for email users.

Manually identifying spam messages is time-consuming and unreliable.

Therefore, an automated classification system is required to analyze email content and distinguish between spam and legitimate messages.

This project addresses the problem by developing a Machine Learning-based classification system that learns patterns from previously labelled email messages and predicts the category of new messages.

## 3. Project Objectives

- Develop an automated email spam detection system.
- Analyze email text using Natural Language Processing techniques.
- Perform text cleaning and preprocessing.
- Convert textual data into numerical features using TF-IDF.
- Train multiple supervised Machine Learning algorithms.
- Compare model performance using evaluation metrics.
- Select the best-performing classification model.
- Develop an interactive Streamlit web application.
- Provide spam classification for user-entered messages.

## 4. Key Features

### Machine Learning

- Four Machine Learning algorithms trained and evaluated.
- TF-IDF-based text feature extraction.
- Automated email classification.
- Performance comparison between models.
- Final model selection based on evaluation results.

### Natural Language Processing

- Text normalization.
- HTML content removal.
- URL and email address removal.
- Number and special-character removal.
- Duplicate text removal.
- Whitespace normalization.

### Streamlit Web Application

The SpamGuard application contains five main sections:

| Section | Description |
|---|---|
| Dashboard | Displays the selected model and important performance metrics. |
| Email Classifier | Allows users to enter email messages and classify them. |
| Model Performance | Displays the comparison of trained models. |
| Visualizations | Presents charts and graphical analysis of the dataset and model results. |
| About Project | Provides information about the project and its technologies. |

### Additional Features

- Load Spam Example.
- Load Legitimate Example.
- Interactive email input.
- Instant classification results.
- Error handling for invalid inputs.
- Graphical performance analysis.

## 5. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Primary programming language |
| Pandas | Data manipulation and analysis |
| NumPy | Numerical operations |
| Scikit-learn | Machine Learning algorithms |
| NLTK | Natural Language Processing |
| PyArrow | Parquet dataset handling |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| WordCloud | Word frequency visualization |
| Streamlit | Interactive web application |
| Joblib | Saving and loading trained models |
| Git | Version control |
| GitHub | Source code management |

## 6. Dataset Information

The project uses the **Email Classification Dataset** available on Hugging Face.

**Dataset ID:** `diegovelilla/email-classification-dataset`

**Dataset Source:** Hugging Face Datasets.

### Dataset Description

The dataset contains 10,900 English email messages divided into training and testing datasets.

| Dataset | Number of Records |
|---|---:|
| Training Dataset | 8,175 |
| Testing Dataset | 2,725 |
| Total | 10,900 |

### Dataset Columns

| Column | Description |
|---|---|
| `text` | Original email message |
| `label` | Classification label |

### Classification Labels

The dataset contains two categories:

- `spam` – Unwanted or spam email messages.
- `not_spam` – Legitimate email messages.

### Dataset Preprocessing Summary

| Description | Training | Testing |
|---|---:|---:|
| Original Records | 8,175 | 2,725 |
| Processed Records | 7,944 | 2,690 |

The preprocessing stage removes duplicate records and overlapping cleaned messages between training and testing datasets.

The processed dataset contains the following additional columns:

- `cleaned_text`
- `split`

**Dataset License:** Refer to the original dataset repository for its current license information.

## 7. Project Folder Structure

The project is organized into source code, trained model files, and application files.

The following shows the main project components. Generated model files and any additional files should match the actual repository.

```text
Spam-Email-Classifier/
│
├── src/
│   ├── train_model.py
│   └── predict.py
│
├── models/
│   └── Trained model and vectorizer files
│
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

## 8. Project Workflow

The complete project follows these stages:

1. Dataset Collection
2. Data Exploration
3. Data Preprocessing
4. Text Cleaning
5. Feature Extraction
6. Model Training
7. Model Evaluation
8. Best Model Selection
9. Model Saving
10. Streamlit Application Development
11. Email Classification

### Workflow Explanation

**Step 1: Dataset Collection**

The email classification dataset is collected from Hugging Face and stored in Parquet format.

**Step 2: Data Exploration**

The dataset is analyzed to understand:

- Number of email messages.
- Spam and legitimate email distribution.
- Missing values.
- Duplicate records.
- Email text characteristics.

**Step 3: Data Preprocessing**

The original email messages are cleaned using text preprocessing techniques.

The preprocessing operations include:

- Converting text into lowercase.
- Unescaping HTML entities.
- Removing HTML tags.
- Removing URLs.
- Removing email addresses.
- Removing numbers.
- Removing non-alphabetic characters.
- Normalizing whitespace.
- Removing duplicate cleaned messages.

**Step 4: Feature Extraction**

TF-IDF (Term Frequency–Inverse Document Frequency) is used to transform email messages into numerical feature vectors.

The following parameters are used:

| Parameter | Value |
|---|---|
| `max_features` | 10,000 |
| `ngram_range` | (1, 2) |
| `stop_words` | English |
| `min_df` | 2 |
| `max_df` | 0.95 |
| `sublinear_tf` | True |

Unigrams and bigrams are used to capture individual words and combinations of two words.

**Step 5: Model Training**

Four supervised Machine Learning algorithms are trained using the extracted TF-IDF features.

**Step 6: Model Evaluation**

The trained models are evaluated using:

- Accuracy
- Precision
- Recall
- F1 Score

**Step 7: Best Model Selection**

The performance of all four models is compared.

Linear SVM achieves the highest reported overall test performance and is selected as the final model.

**Step 8: Model Saving**

The trained classification model and TF-IDF vectorizer are saved using Joblib for reuse in the application.

**Step 9: Application Development**

A Streamlit web application is developed to allow users to enter email messages and receive classification results.

## 9. Machine Learning Algorithms

Four classification algorithms are implemented.

### 1. Multinomial Naive Bayes

Multinomial Naive Bayes is a probabilistic classification algorithm commonly used for text classification.

It predicts the class of an email based on the probability of its extracted word features.

### 2. Logistic Regression

Logistic Regression is a supervised classification algorithm that estimates the probability of an input belonging to a particular class.

It is commonly used for binary classification problems.

### 3. Random Forest Classifier

Random Forest is an ensemble learning algorithm that combines multiple decision trees to improve classification performance.

It uses the predictions of multiple trees to determine the final class.

### 4. Linear Support Vector Machine

Linear SVM is a supervised learning algorithm that identifies an optimal decision boundary between different classes.

It is particularly effective for high-dimensional text classification problems.

Linear SVM achieved the best reported overall performance in this project and was selected as the final model.

## 10. Model Evaluation Results

All four trained models were evaluated using the processed testing dataset containing 2,690 email messages.

### Test Dataset Performance

| Algorithm | Accuracy | Precision | Recall | F1 Score |
|---|---:|---:|---:|---:|
| Multinomial Naive Bayes | 99.67% | 99.71% | 99.64% | 99.67% |
| Logistic Regression | 99.55% | 99.93% | 99.20% | 99.56% |
| Random Forest | 98.29% | 100.00% | 96.65% | 98.30% |
| Linear SVM | **99.81%** | **99.93%** | **99.71%** | **99.82%** |

### Best Model

**Selected Algorithm: Linear Support Vector Machine (Linear SVM)**

Linear SVM achieved the highest reported overall performance among the four evaluated algorithms.

| Evaluation Metric | Performance |
|---|---:|
| Accuracy | 99.81% |
| Precision | 99.93% |
| Recall | 99.71% |
| F1 Score | 99.82% |

These results indicate that the selected model performs effectively on the processed testing dataset.

*Note: These metrics represent performance on the available test dataset and do not guarantee identical performance on unseen real-world emails.*

## 11. Streamlit Web Application – SpamGuard

SpamGuard provides an interactive interface for classifying email messages.

The application is developed using Streamlit and integrates the trained Linear SVM model with the saved TF-IDF vectorizer.

### Application Sections

**1. Dashboard**

Displays:

- Best-performing model.
- Accuracy.
- Precision.
- F1 Score.

**2. Email Classifier**

Users can:

- Enter an email message.
- Load a spam example.
- Load a legitimate email example.
- Click the Analyze Email button.
- View the final classification result.

The application displays one of the following results:

**Spam Email Detected**

Final Classification: `SPAM`

**Legitimate Email**

Final Classification: `NOT SPAM`

**3. Model Performance**

Displays the comparison of all four trained algorithms using:

- Accuracy
- Precision
- Recall
- F1 Score

**4. Visualizations**

The application provides eight visualizations covering:

- Class distribution.
- Email length analysis.
- Spam word frequency.
- Legitimate email word frequency.
- Spam word cloud.
- Legitimate email word cloud.
- Confusion matrix.
- Model performance comparison.

**5. About Project**

Provides an overview of SpamGuard, its objectives, technologies, and Machine Learning implementation.

## 12. Installation and Setup

Follow these instructions to run the project locally.

### Prerequisites

Make sure the following software is installed:

- Python 3.10 or later.
- pip.
- Git.
- Visual Studio Code (recommended).

### Step 1: Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### Step 2: Navigate to the Project Directory

```bash
cd Spam-Email-Classifier
```

### Step 3: Create a Virtual Environment

```bash
python -m venv venv
```

### Step 4: Activate the Virtual Environment

**Windows PowerShell:**

```powershell
.\venv\Scripts\Activate.ps1
```

**Windows Command Prompt:**

```cmd
venv\Scripts\activate
```

### Step 5: Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### Step 6: Run the Streamlit Application

```bash
python -m streamlit run app.py
```

### Step 7: Open the Application

Open the following address in your browser:

```text
http://localhost:8501
```

The SpamGuard application will be available locally.

## 13. Model Files

The trained models are stored in the `models/` directory.

The project uses the following model components:

| Component | Description |
|---|---|
| Trained classifier | Final trained Linear SVM model |
| TF-IDF vectorizer | Saved text feature extraction object |
| Model comparison data | Performance information for trained algorithms |

These files allow the Streamlit application to load the trained model without repeating the entire training process.

## 14. Evaluation Metrics Explained

The project uses four standard classification evaluation metrics.

**Accuracy**

Measures the percentage of correctly classified email messages.

**Precision**

Measures how many messages predicted as spam were actually spam.

**Recall**

Measures how many actual spam messages were correctly identified.

**F1 Score**

Represents the harmonic mean of precision and recall.

These metrics provide a comprehensive understanding of the classification model's performance.

## 15. Results and Conclusion

The SpamGuard project successfully implements an automated email spam classification system using Natural Language Processing and Machine Learning.

Four different classification algorithms were trained and evaluated using TF-IDF features.

Among the evaluated models, Linear SVM achieved the highest reported overall performance with:

- Accuracy: 99.81%
- Precision: 99.93%
- Recall: 99.71%
- F1 Score: 99.82%

The selected model was integrated into a Streamlit application that enables users to classify email messages through an interactive interface.

The project demonstrates how Natural Language Processing and supervised Machine Learning can be combined to develop an effective text classification application.

## 16. Future Enhancements

Possible future improvements include:

- Integrating real-time email classification with email services.
- Adding phishing email detection.
- Supporting multiple languages.
- Implementing advanced NLP techniques.
- Exploring transformer-based models such as BERT.
- Improving detection of previously unseen spam patterns.
- Deploying the application as a publicly accessible web service.
- Adding additional security and email analysis features.

## 17. Limitations

- The model is trained on the available English-language dataset.
- Classification performance depends on the quality and representativeness of the training data.
- New spam patterns may not always be identified correctly.
- The application currently classifies text entered by the user rather than connecting directly to an email inbox.
- The application does not provide a calibrated spam probability or confidence score.

## 18. Project Information

| Category | Details |
|---|---|
| Project Name | SpamGuard |
| Project Title | Spam Email Classification Using Machine Learning |
| Domain | Artificial Intelligence and Machine Learning |
| Subdomain | Natural Language Processing |
| Programming Language | Python |
| Machine Learning Type | Supervised Learning |
| Problem Type | Binary Text Classification |
| Best Model | Linear Support Vector Machine |
| Frontend | Streamlit |
| Dataset | Hugging Face Email Classification Dataset |

## 19. Author

**Sakthiya D**

B.Tech – Artificial Intelligence and Data Science

GitHub: [sakthiyad2](https://github.com/sakthiyad2)

LinkedIn: [sakthiya-d](https://www.linkedin.com/in/sakthiya-d/)


<p align="center">
  <b>SpamGuard – Making Email Classification Smarter with Machine Learning.</b>
</p>