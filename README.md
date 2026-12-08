# NLP Sentiment Analysis — Food Delivery Reviews (Learning Lab)

This repository documents an end-to-end **Natural Language Processing (NLP)** learning project. The objective is to take raw, noisy customer reviews from food delivery orders, clean and normalize the text, convert words into numerical features, and train Machine Learning classifiers to predict whether a review is **Positive** or **Negative**.

---

## What I Learned (Concept Explanations)

### 1. Text Cleaning with Regular Expressions (Regex)
Real-world text data is rarely clean—it often contains random symbols like `@`, `#`, `%`, `£`, or `~` that add noise without helping a model understand sentiment. Using Regular Expressions (`re.sub`), we strip out unwanted special characters while intentionally keeping standard sentence punctuation (`.`, `!`, `?`). Preserving these punctuation marks is important because they allow us to accurately detect sentence boundaries during sentence segmentation later in the pipeline.

### 2. Text Normalization (Lowercasing)
Computers treat `"Delicious"`, `"delicious"`, and `"DELICIOUS"` as three completely different words because of capitalization. Lowercasing converts all text into a single uniform format, reducing vocabulary size and preventing duplicate features. While lowercasing works well for general sentiment analysis, it is worth noting that in some specialized NLP tasks (like Named Entity Recognition), case differences such as `"US"` (country) vs. `"us"` (pronoun) carry important meaning.

### 3. Stemming vs. Lemmatization
Words appear in many grammatical variations—for example, *"delivering"*, *"delivered"*, and *"delivers"* all share the same core meaning. **Stemming** (using `PorterStemmer`) applies fast rule-based chopping to remove word endings, which sometimes produces truncated fragments and struggles with irregular words (for instance, *"ate"* does not reduce to *"eat"*). **Lemmatization** (using `WordNetLemmatizer`) is more linguistically informed: it uses a dictionary to return valid base words (lemmas), though it requires Part-of-Speech (POS) context to accurately lemmatize verbs.

### 4. Tokenization & Sentence Segmentation
Before text can be analyzed or fed into a model, it must be broken down into smaller pieces. **Sentence Segmentation** splits a multi-sentence review into individual sentences using punctuation boundaries. **Word Tokenization** (using `TreebankWordTokenizer`) breaks each sentence into individual words and punctuation tokens, forming the building blocks for stemming, lemmatization, and feature extraction.

### 5. Visual Exploration (WordCloud)
A WordCloud gives a quick visual summary of the most frequent terms in a text corpus. Words that appear more often are displayed larger and bolder, making it easy to spot dominant themes in customer feedback (such as *delivery*, *food*, *order*, *service*) before building any models.

![Word Cloud of Food Delivery Reviews](images/wordcloud.png)

### 6. Feature Extraction: Bag of Words vs. TF-IDF
Machine Learning algorithms cannot read raw English text—they only understand numbers. We compared two classic vectorization methods to convert text into numerical matrices:
- **Bag of Words (`CountVectorizer`):** Counts how many times each word appears in a review. It is simple and intuitive, but it treats common filler words (like *"the"*, *"and"*, *"was"*) with the same weight as sentiment-heavy words.
- **TF-IDF (`TfidfVectorizer`):** Stands for *Term Frequency–Inverse Document Frequency*. It rewards words that appear frequently in a specific review while penalizing words that appear across almost all reviews. This naturally highlights discriminative sentiment words like *"delicious"*, *"soggy"*, *"rude"*, or *"fantastic"*.

### 7. Classification & Evaluation (Small-Dataset Lesson)
We trained and compared a **Decision Tree Classifier** and a **Random Forest Classifier** on both BoW and TF-IDF features using a 75/25 stratified train-test split, evaluating them with **Accuracy** and a **Confusion Matrix**. An important takeaway from this lab is that on very small datasets (16 reviews total, 4 in the test set), accuracy can jump drastically (by 25% per single sample), which is why real-world NLP models require larger corpora and cross-validation for reliable benchmarking.

---

## Project Structure
- `nlp_seminar_activity.ipynb` — Complete code walkthrough from raw text to classification.
- `images/wordcloud.png` — Visual frequency plot of cleaned review terms.
- `requirements.txt` — Python dependencies needed to reproduce the notebook.

## How to Run Locally
1. Clone this repository.
2. Install dependencies: `pip install -r requirements.txt`
3. Open `nlp_seminar_activity.ipynb` in VS Code or Jupyter Notebook and click **Run All**.
