# 🛍️ Product Category Classification using Classical NLP

> A complete end-to-end Natural Language Processing project that explores product category classification using classical machine learning techniques. This project includes custom implementations of Count Vectorizer and Multinomial Naive Bayes, extensive feature engineering experiments, and comparisons with Scikit-Learn implementations.

---

## 📌 Project Overview

Online retail platforms contain millions of products that must be organized into appropriate categories for search, recommendations, and inventory management.

This project investigates how classical Natural Language Processing (NLP) techniques can automatically classify products into their correct categories using only textual information.

The project follows an end-to-end machine learning workflow:

- Exploratory Data Analysis (EDA)
- Text preprocessing
- Feature engineering
- Count Vectorizer implementation from scratch
- Multinomial Naive Bayes implementation from scratch
- Model evaluation
- Comparison against Scikit-Learn
- Feature engineering experiments
- Web application deployment

The goal was **not only to build an accurate classifier, but also to understand how every component works internally.**

---

# 📂 Dataset

Dataset:

**Retail Products Classification (Kaggle Competition)**

Each product contains:

| Column      | Description                 |
| ----------- | --------------------------- |
| ImgId       | Image identifier (not used) |
| Title       | Product title               |
| Description | Product description         |
| Category    | Product category            |

After removing rows with missing descriptions:

- **45,187 products**
- **21 balanced categories**

---

# 🔍 Exploratory Data Analysis

Before building any models, the dataset was explored to better understand its characteristics.

### Data Quality

- Removed approximately 1,000 rows with missing descriptions.
- Verified that all categories were relatively balanced.
- Investigated title and description length distributions.

### Text Exploration

Generated the most frequent words for every category.

This analysis revealed:

- Common stop words dominating the vocabulary.
- HTML/XML leakage inside product descriptions.
- Marketing boilerplate repeated across multiple categories.

Example:

```
<w:WordDocument>
...
```

These artifacts motivated the preprocessing pipeline.

---

# 🧹 Text Preprocessing

The preprocessing pipeline consisted of:

- Lowercasing text
- Removing HTML/XML using BeautifulSoup
- Removing punctuation
- Tokenization
- Stopword removal using NLTK

Pipeline:

```
Raw Text
    ↓
Lowercase
    ↓
Remove HTML/XML
    ↓
Remove punctuation
    ↓
Tokenize
    ↓
Remove stopwords
```

---

# 🏗️ Count Vectorizer (From Scratch)

Instead of immediately using Scikit-Learn, Count Vectorizer was implemented from scratch to understand how text is transformed into numerical vectors.

The implementation includes:

- Vocabulary construction
- Token indexing
- Bag-of-Words representation
- Sparse count vectors

After implementation, the output was compared against Scikit-Learn's CountVectorizer.

---

# 🤖 Multinomial Naive Bayes (From Scratch)

A complete implementation of Multinomial Naive Bayes was built using NumPy.

Implemented components include:

- Prior probability estimation
- Likelihood estimation
- Laplace smoothing
- Log probabilities
- Vectorized prediction
- Class scoring

The implementation produced identical predictions and evaluation metrics to Scikit-Learn's implementation.

---

# 📊 Experiments

Several experiments were performed throughout the project.

## Experiment 1

### Count Vectorizer vs TF-IDF

Compared feature representations using:

- Count Vectorizer
- TF-IDF Vectorizer

---

## Experiment 2

### Naive Bayes vs Logistic Regression

Compared two classical machine learning algorithms:

- Multinomial Naive Bayes
- Logistic Regression

---

## Experiment 3

### Feature Representation

Three different text inputs were evaluated:

- Description only
- Title only
- Title + Description

---

# 📈 Results

The following observations were made:

- Product titles are surprisingly informative.
- Combining title and description consistently produced the best results.
- Logistic Regression outperformed Multinomial Naive Bayes.
- TF-IDF significantly improved Logistic Regression.
- Naive Bayes achieved nearly identical performance with Count Vectorizer and TF-IDF.

### Best Performing Pipeline

```
Title + Description
        ↓
TF-IDF Vectorizer
        ↓
Logistic Regression
```

### Performance

| Model                                                  | Accuracy  |
| ------------------------------------------------------ | --------- |
| Custom Naive Bayes                                     | 73.9%     |
| Scikit-Learn Naive Bayes                               | 73.9%     |
| Logistic Regression (Count)                            | 75.4%     |
| **Logistic Regression (TF-IDF)**                       | **77.5%** |
| **Title + Description + TF-IDF + Logistic Regression** | **≈81%**  |

---

# 📷 Results Visualization

<p align="center">
<img src="app\templates\stattic\assets\download.png" width="900">
</p>

---

# 🛠 Technologies Used

- Python
- NumPy
- Pandas
- Scikit-Learn
- NLTK
- BeautifulSoup
- Matplotlib
- Seaborn (optional)
- Jupyter Notebook

-

# 🚀 Running the Project

Refer to **SETUP.md** for instructions on running the project.

---

# 💡 Key Learnings

Through this project I learned:

- How text data is represented numerically.
- How Count Vectorizer works internally.
- How sparse document-term matrices are constructed.
- Why Laplace smoothing is necessary.
- Why log probabilities prevent numerical underflow.
- How Multinomial Naive Bayes performs classification.
- Why Logistic Regression often outperforms Naive Bayes for text classification.
- The impact of feature engineering on model performance.
- How to compare machine learning models using precision, recall, F1-score, and accuracy.

---

# 🔮 Future Improvements

Potential extensions include:

- Word embeddings (Word2Vec / GloVe)
- FastText
- Support Vector Machines
- Character n-grams
- Hyperparameter optimization
- Transformer models (BERT)
- Multimodal classification using both text and product images

---

# 📚 References

- CS229 — Stanford University (Andrew Ng)
- Scikit-Learn Documentation
- NLTK Documentation
- BeautifulSoup Documentation
- Kaggle Retail Product Classification Dataset

---

# ⭐ Acknowledgements

This project was completed as part of my journey toward becoming an AI Engineer by implementing classical NLP algorithms from first principles before using production-ready libraries.
