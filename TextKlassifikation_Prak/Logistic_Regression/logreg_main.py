# Author: Steffen Frenzel
# Date: 10.08.2023

########################################

# This script uses the logistic regression model that is defined in the logreg_functions script and classifies unseen data from the projects dataset.

########################################

from logreg_functions import log_reg_model, evaluate_logreg, vectorize_data, compute_labels
from SmallTalk.code.utilities import get_input_root
#from MA.code.utilities import get_input_root
import pandas as pd
import os

root = get_input_root()
inputRoot = root + '/dataset/vectors/input_logreg.csv'
inputRoot_labels = root + '/training/manual_annotation/main/training_labels.csv'
outputRoot = root + "/dataset/ratings"


# Define the count of labelled utterances. Necessary, if all items are provided in one csv file.
labelled_utr = 2500

# Prepare unlabeled utterances for output.
data = pd.read_csv(inputRoot, usecols=["annotation_item"])
data = data.drop(range(0, labelled_utr), axis=0)

annotation_items = data["annotation_item"].tolist()
predicted_ratings = []

# Call the tf-idf vectorizing function defined in the logreg_functions script.
vectors = vectorize_data(inputRoot)
training_vectors = vectors[0:labelled_utr]
unseen_vectors = vectors[labelled_utr:]

training_labels = compute_labels(inputRoot_labels)
labels = pd.read_csv(inputRoot_labels, usecols=["binary_ratings"])

# Call the logistic regression model defined in the logreg_functions script and use vectorized data as input.
y_val, y_val_pred, y_unseen, probs = log_reg_model(training_vectors, training_labels, unseen_vectors)

prob_list = []
for prob in probs:
    prob_list.append(prob[1])

# Rebuild Dataframe containing unseen data and their predicted labels.
dictionary = {"annotation_items": annotation_items, "ratings": y_unseen}
df = pd.DataFrame(dictionary)
df.to_csv(os.path.join(outputRoot, "predictions_ratings.csv"), index=False, encoding='utf-8')

# Evaluate the models performance on the test set using the function defined in the logreg script.
evaluate_logreg(y_val, y_val_pred)

# Save probabilities to a separate file, so probability distribution can analysed later.
dictionary_probs = {"annotation_items": annotation_items, "probabilities": prob_list}
df_probs = pd.DataFrame(dictionary_probs)
df_probs.to_csv(os.path.join(outputRoot, "predictions_probabilities.csv"), index=False, encoding='utf-8')
