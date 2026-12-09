# News Article Category Classifier

Multiclass text classification of news articles into 14 categories, with a web app built in Streamlit.

**Live app:** https://nlp-project-cp3ekyxtdqbndreyhqqezm.streamlit.app/

**Dataset source:** https://www.kaggle.com/datasets/timilsinabimal/newsarticlecategories?resource=download

## Project summary

| Item | Details |
|---|---|
| Dataset | 6,877 news articles, 14 categories |
| Input text | `title` and `body` joined into one text column |
| Target | `category` |
| Preprocessing | Lowercasing, removing URLs, emails, HTML and non-letters, stopword removal, lemmatization |
| Text representation | TF-IDF (unigrams and bigrams, 50,000 features) |
| Models trained | Multinomial Naive Bayes, Logistic Regression, Linear SVM |
| Best model | Logistic Regression (accuracy about 0.82, macro F1 about 0.81) |
| Evaluation | Accuracy, precision, recall, F1-score, confusion matrix |

Logistic Regression was chosen as the final model because it performed as well as the Linear SVM and, unlike the SVM, it outputs class probabilities for the confidence scores shown in the app.

## Repository contents

| File or folder | Purpose |
|---|---|
| `step1_data_exploration.ipynb` | Dataset information, missing values, duplicates, class distribution |
| `step2_preprocessing.ipynb` | Text cleaning and preprocessing |
| `step3_vectorize_and_train.ipynb` | Train/test split, TF-IDF, model training |
| `step4_evaluation.ipynb` | Metrics, confusion matrices, best-model selection |
| `step5_streamlit_app.ipynb` | Creates `app.py` and `requirements.txt` and tests the predictions |
| `app.py` | Streamlit web application |
| `requirements.txt` | Libraries needed to run the app |
| `models/` | Saved model (`best_model.joblib`) and vectorizer (`tfidf_vectorizer.joblib`) |
| `Evaluation results/` | Model comparison table, classification reports, confusion matrices |
| `class_distribution.png` | Class distribution plot |

## Dataset

The dataset is not stored in this repository because of its size. Download it from the source link above and save it as `news-article-categories.csv`.

## Run the app locally

```
pip install -r requirements.txt
streamlit run app.py
```

## Rerun the whole project

1. Download the dataset and put it in the same folder as the notebooks.
2. Run the notebooks in order, from `step1` to `step4`.
3. Run `step5_streamlit_app.ipynb`, or use the `app.py` already in this repository.

## How the app works

The user enters a news headline or article. The app cleans the text in the same way as during training, converts it with the saved TF-IDF vectorizer, and the saved Logistic Regression model predicts the category. The app shows the predicted class, its confidence and the probabilities of the top categories.
