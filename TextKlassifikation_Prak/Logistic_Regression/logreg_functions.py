# Author: Steffen Frenzel
# Date: 10.08.2023

########################################

# In this script a logistic regression model is created and tuned to perform binary small talk classification.

########################################

from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

import pandas as pd

from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from HanTa import HanoverTagger as ht

import statistics

from SmallTalk.code.utilities import get_input_root

# Import list of german stopwords from nltk and define vectorizer.
german_stop_words = stopwords.words('german')
tfidf_vectorizer = TfidfVectorizer(input='content', stop_words=german_stop_words)
root = get_input_root()

def log_reg_model(training_data, training_labels, unseen_data):
    print("Training LogReg model...")

    # Next, the built-in split function from sklearn is used to create training and test set.
    # The random_state variable makes sure, that the sets are split in exactly the same way everytime,
    # so the results are reproducible.
    x_train, x_val, y_train, y_val = train_test_split(training_data, training_labels, test_size=0.3, random_state=42)
    x_unseen = unseen_data

    # Create and train a Logistic Regression model. The built-in function from sklearn is used for this.
    logreg_model = LogisticRegression(penalty='l2', solver='liblinear', C=1.0)
    logreg_model.fit(x_train, y_train)

    # Predict the labels on the validation set to evaluate performance.
    print("Predicting labels...")
    y_val_pred = logreg_model.predict(x_val)

    # Instead of predicting the labels, the probabilities for the unseen data are extracted.
    # This way its possible to modify the decision boundary by hand.
    probs = logreg_model.predict_proba(x_unseen)

    # Now the decision boundary is set, based on the probability for the positive class.
    decision_boundary = 0.5

    # The unseen data is now manually classified based on the decision boundary.
    y_unseen = [1 if prob[1] >= decision_boundary else 0 for prob in probs]

    dictionary = {"test_ratings": y_val, "predictions": y_val_pred}
    df = pd.DataFrame(dictionary)
    df.to_csv(root + "/dataset/ratings/test_pred.csv")
    return y_val, y_val_pred, y_unseen, probs


# Define a function that evaluates the performance of the classifier on the test set.
def evaluate_logreg(y_val, y_val_pred):
    # Evaluate the model using the built-in function from sklearn.
    print("Evaluating model performance...")
    accuracy = accuracy_score(y_val, y_val_pred)
    classification_rep = classification_report(y_val, y_val_pred)

    print(f"Accuracy: {accuracy:.2f}")
    print(f"Classification Report:\n{classification_rep}")


# Define a function that prepares the unseen data from the dataset for classification.
def vectorize_data(csvpath):
    print("Calculating vectors...")
    with open(csvpath, mode="r", encoding="utf-8") as input_data:
        data = pd.read_csv(input_data, usecols=["preceding_utterance", "following_utterance", "annotation_item"])

    # Store utterances in lists for vectorizing.
    preceding_utterances = data["preceding_utterance"].tolist()
    following_utterances = data["following_utterance"].tolist()
    annotation_items = data["annotation_item"].tolist()

    # Loop for safety. Vectorizer crashes if empty string is provided.
    for item in preceding_utterances:
        if item == "":
            item.replace("", " ")
    for item in following_utterances:
        if item == "":
            item.replace("", " ")
    for item in annotation_items:
        if item == "":
            item.replace("", " ")

    # Combine preceding, following and annotation item, so it can be vectorized together.
    combined_utterances = []
    utterance_index = 0
    while utterance_index < len(annotation_items):
        combined_utterance = str(preceding_utterances[utterance_index]) + str(annotation_items[utterance_index]) + \
                             str(following_utterances[utterance_index])
        combined_utterances.append(combined_utterance)
        utterance_index += 1

    annotation_items_token = []
    tagger = ht.HanoverTagger('morphmodel_ger.pgz')

    # Tokenize words using nltk. Use this if context should not be taken into account.
    #for item in annotation_items:
    #    words = word_tokenize(str(item), language='german')
    #    sentence_lem = ''
    #    for w in words:
    #        lemma = tagger.analyze(w)
    #        sentence_lem += lemma[0] + ' '
    #    annotation_items_token.append(sentence_lem)

    # Use this if context should be taken into account.
    for item in combined_utterances:
        words = word_tokenize(str(item), language='german')
        sentence_lem = ''
        for w in words:
            lemma = tagger.analyze(w)
            sentence_lem += lemma[0] + ' '
        annotation_items_token.append(sentence_lem)

    # Vectorize each word in each utterance using tf-idf.
    vectors_items = tfidf_vectorizer.fit_transform(annotation_items_token)

    return vectors_items


def compute_labels(csvpath):
    with open(csvpath, mode="r", encoding="utf-8") as input_data:
        data = pd.read_csv(input_data, usecols=["rating_x", "rating_y"])

    # Calculate mean of ratings. If you want to filter ratings, it should be done before calculating the mean.
    rating_1 = data["rating_x"].tolist()
    rating_2 = data["rating_y"].tolist()
    labels = [statistics.mean(utr) for utr in zip(rating_1, rating_2)]
    labels_binary = []

    # Compute binary ratings from the means.
    counter_0 = 0
    counter_1 = 0
    for item in labels:
        if item < 3.5:
            labels_binary.append(0)
            counter_0 += 1
        elif item >= 3.5:
            labels_binary.append(1)
            counter_1 += 1

    print("label 0: " + str(counter_0))
    print("label_1: " + str(counter_1))

    dictionary = {"labels_binary": labels_binary}
    df = pd.DataFrame(dictionary)
    df.to_csv(root + "/training/manual_annotation/main/labels_binary.csv")
    return labels_binary
