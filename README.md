# Fake News Detector

A machine learning-based application that classifies news articles as potentially **FAKE** or **REAL** using Python and Streamlit.

## Project Overview

The Fake News Detector analyses a news headline and its article text and predicts whether the content resembles fake or real news based on patterns learned from a labelled dataset.

## Features

- Enter a news headline and article.
- Text preprocessing and cleaning.
- TF-IDF feature extraction.
- Machine learning classification.
- Comparison of Logistic Regression, Naive Bayes and SGD Classifier.
- Interactive Streamlit interface.
- Prediction result with a disclaimer.

## Technologies Used

- Python
- Pandas
- Scikit-learn
- TF-IDF Vectorizer
- Streamlit

## Machine Learning Workflow

1. Load and explore the news dataset.
2. Clean and preprocess the text.
3. Combine headlines and article content.
4. Convert text into numerical features using TF-IDF.
5. Train and evaluate three machine learning algorithms.
6. Save the best-performing model.
7. Use Streamlit to make predictions.

## Model Evaluation

Three machine learning algorithms were trained and evaluated:

| Algorithm | Accuracy |
|---|---:|
| Logistic Regression | 98.53% |
| Naive Bayes | 95.12% |
| SGD Classifier | 98.77% |

**Best-performing model:** SGD Classifier (98.77% test accuracy).

*Note: These results are from the project's existing test dataset and do not guarantee the same performance on unseen real-world news.*

## How to Run the Project

Clone this repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

Move into the project folder:

```bash
cd Fake-News-Detector
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
streamlit run app.py
```

## Dataset

The application uses a labelled fake and real news dataset. Check the dataset's licence and access instructions before redistributing it.

## Disclaimer

This application is an educational machine learning project. Its predictions are based on patterns learned from training data and do not establish whether a news story is factually true. Always verify news through reliable sources.

## Author

Created as a machine learning project using Python and Streamlit.
<img width="1891" height="1000" alt="image" src="https://github.com/user-attachments/assets/5c0c5985-be65-42d7-981c-8eb079741726" />
