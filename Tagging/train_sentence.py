"""
This script fine-tunes a pretrained DistilBERT model to perform sentiment classification 
on custom sentence-level data using a 7-point scale (mapped internally to 0–6).

The workflow includes:
1. Reading a labeled CSV file containing sentences and sentiment labels (1–7).
2. Mapping labels to a zero-based index (0–6) to match model expectations.
3. Splitting the dataset into training and validation sets using stratified sampling.
4. Converting pandas DataFrames into Huggingface Datasets.
5. Tokenizing the text using DistilBERT's tokenizer.
6. Formatting the dataset to provide input tensors for PyTorch.
7. Initializing a DistilBERT model with a classification head for 7 classes.
8. Setting up training arguments (e.g., batch size, number of epochs, saving behavior).
9. Using Huggingface's Trainer class to handle training, evaluation, logging, and saving.
10. Saving the final trained model to disk.

Requirements:
- Transformers
- Datasets
- scikit-learn
- pandas
- torch

Input CSV file format:
- Must contain columns: 'sentence' and 'sentence_label'
- Labels must be integers from 1 to 7 (inclusive), which are internally converted to 0–6.

Note:
- The best-performing model (based on validation loss) is automatically restored at the end.
- Only one checkpoint is saved to reduce storage (save_total_limit=1).

Example CSV row:
    sentence: "I felt really tired and sad today."
    sentence_label: 2
"""

from datasets import Dataset
from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification, Trainer, TrainingArguments
from sklearn.model_selection import train_test_split
import pandas as pd
import torch

# Load and split CSV
df = pd.read_csv("dataset/my_sentence_labeling.csv")
df = df[["sentence", "sentence_label"]].dropna()
df["sentence_label"] = df["sentence_label"].astype(int) - 1  # Ensure integer type, Labels: 0–6 statt 1–7

train_df, val_df = train_test_split(df, test_size=0.2, stratify=df["sentence_label"], random_state=42)
train_dataset = Dataset.from_pandas(train_df)
val_dataset = Dataset.from_pandas(val_df)

# Load tokenizer
tokenizer = DistilBertTokenizerFast.from_pretrained("distilbert-base-uncased")

def tokenize(example):
    return tokenizer(example["sentence"], truncation=True, padding="max_length")

# 🟢 Tokenize before using set_format
train_dataset = train_dataset.map(tokenize, batched=True)
val_dataset = val_dataset.map(tokenize, batched=True)

# Rename label column to 'labels' and ensure proper format
train_dataset = train_dataset.rename_column("sentence_label", "labels")
val_dataset = val_dataset.rename_column("sentence_label", "labels")

# Ensure labels are integers
def convert_labels_to_int(example):
    example["labels"] = int(example["labels"])
    return example

train_dataset = train_dataset.map(convert_labels_to_int)
val_dataset = val_dataset.map(convert_labels_to_int)

# Set dataset format for PyTorch  
train_dataset.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])
val_dataset.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])

# Define model
model = DistilBertForSequenceClassification.from_pretrained("distilbert-base-uncased", num_labels=7)

# Training config
training_args = TrainingArguments(
    output_dir="./sentiment_model",
    eval_strategy="epoch",
    save_strategy="epoch",
    logging_strategy="epoch",
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    num_train_epochs=5,
    weight_decay=0.01,
    save_total_limit=1,
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss"
)

# Create Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
)

# Train and save model
trainer.train()
trainer.save_model("./sentiment_model")
