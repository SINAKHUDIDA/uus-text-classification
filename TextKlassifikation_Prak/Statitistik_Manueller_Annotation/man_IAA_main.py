
# Author: Steffen Frenzel
# Date: 03.07.2023

########################################

# This script computes the inter annotator agreement of the manual annotation.

########################################

from sklearn.metrics import cohen_kappa_score
import pandas as pd
from SmallTalk.code.utilities import get_input_root

# Define roots.
root = get_input_root()
outputRoot = root + '/training/manual_annotation/main/IAA.txt'

# Read csv file, only use the ratings.
# pd.read_csv takes input root as first argument, usecols is an optional argument
# to specify a list of column names you want to use.
data = pd.read_csv(root + '/training/manual_annotation/main/combined_new.csv',
                   usecols=["rating_1", "rating_2"])

# Save ratings of each annotator in separate lists.
ann_1 = data["rating_1"].tolist()
ann_2 = data["rating_2"].tolist()

# Create lists with actual scores from the Likert-Scale.
#list1 = [abigail, klym]

# Create lists with binary scores calculated from the Likert-ratings.
ann_1_binary = []
ann_2_binary = []

for item in ann_1:
    if item < 4:
        ann_1_binary.append(0)
    elif item >= 4:
        ann_1_binary.append(1)

for item in ann_2:
    if item < 4:
        ann_2_binary.append(0)
    elif item >= 4:
        ann_2_binary.append(1)


# Print the tables for both the Likert ratings and the binary ratings.
# The kappa function takes to lists as input. Make sure the lists only include floats or integers and are equally long.
# It compares each annotation pair and computes the agreement for the whole study.
cohens_kappa_con = cohen_kappa_score(ann_1, ann_2)
print("Cohens Kappa Likert Data:")
print(cohens_kappa_con)
cohens_kappa_bin = cohen_kappa_score(ann_1_binary, ann_2_binary)
print("Cohens Kappa Binary Data:")
print(cohens_kappa_bin)

# Save the results to a txt file and save it in output root.
with open(outputRoot, 'w', encoding='utf-8') as outputfile:
    outputfile.write("Cohen's Kappa Likert Data: ")
    outputfile.write(str(cohens_kappa_con))
    outputfile.write("\nCohen's Kappa Binary Data: ")
    outputfile.write(str(cohens_kappa_bin))
