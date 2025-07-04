
# Author: Steffen Frenzel
# Date: 20.08.2023

########################################

# This script creates a bar chart showing the distribution of the manual ratings over the Likert scale.

########################################

import pandas as pd
import numpy as np

from tabulate import tabulate

from matplotlib import pyplot as plt
plt.style.use('seaborn-darkgrid')

from SmallTalk.code.utilities import get_input_root

# Define roots.
root = get_input_root()
outputRoot = root + '/training/manual_annotation/main/distribution_2.txt'

# Read csv file, only use the ratings.
data = pd.read_csv(root + '/training/manual_annotation/main/combined_new.csv',
                   usecols=["rating_1", "rating_2"])

# save ratings to lists.
ann_1 = data["rating_1"].tolist()
ann_2 = data["rating_2"].tolist()

# Create counters for the different ratings from both annotators.
a_1 = 0
a_2 = 0
a_3 = 0
a_4 = 0
a_5 = 0
a_6 = 0

k_1 = 0
k_2 = 0
k_3 = 0
k_4 = 0
k_5 = 0
k_6 = 0

# Iterate through the lists and count all the ratings.
for item in ann_1:
    if item == 1:
        a_1 += 1
    elif item == 2:
        a_2 += 1
    elif item == 3:
        a_3 += 1
    elif item == 4:
        a_4 += 1
    elif item == 5:
        a_5 += 1
    elif item == 6:
        a_6 += 1

for item in ann_2:
    if item == 1:
        k_1 += 1
    elif item == 2:
        k_2 += 1
    elif item == 3:
        k_3 += 1
    elif item == 4:
        k_4 += 1
    elif item == 5:
        k_5 += 1
    elif item == 6:
        k_6 += 1

# Now create three lists. 'Values' includes the headers.
# The other two lists include the counts for both annotators.
# All lists have to be equally long.
values = ['1', '2', '3', '4', '5', '6']
distribution_ann_1 = [a_1, a_2, a_3, a_4, a_5, a_6]
distribution_ann_2= [k_1, k_2, k_3, k_4, k_5, k_6]

# Combine the lists to one list, then create a table from there.
distribution = [values, distribution_ann_1, distribution_ann_2]
distribution_table = tabulate(distribution, headers="firstrow", tablefmt="fancy_grid")
print(distribution_table)

# Create a plot using matplotlib.
# First, define elements to be shown on x-axis.
x_axis = np.arange(len(values))

# Create the bars from the data in the lists. Place them in different spots on the x-axis to make sure they don't overlap.
# Define width of bars and colors using the rgb-scheme.
plt.bar(x_axis - 0.1, distribution_ann_1, width=0.2, color=(0.1, 0.8, 0.95), label='ann1')
plt.bar(x_axis + 0.1, distribution_ann_2, width=0.2, color=(0.30, 0.46, 0.50), label='ann2')

# Create labels  scales for the axis.
plt.title('Distribution of manual annotation', fontsize=16)
plt.xlabel('Likert Scale', fontsize=14)
plt.ylabel('Counts', fontsize=14)
plt.xticks(x_axis, values)

# Create legend and other fancy stuff.
plt.legend()
plt.grid(True)

# Print the plot.
plt.show()

# Save the table in a txt file and store in outputroot.
with open(outputRoot, 'w', encoding='utf-8') as outputfile:
    outputfile.write(distribution_table)
