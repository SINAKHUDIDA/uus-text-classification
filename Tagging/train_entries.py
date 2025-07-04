from datasets import Dataset
from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification, Trainer, TrainingArguments
from sklearn.model_selection import train_test_split
import pandas as pd
import torch
import csv

# 1. CSV laden (achte auf Anführungszeichen wegen Kommas im Text!)
df = pd.read_csv(
    "dataset/training_data/my_entries_labeling.csv",
    quotechar='"',
    encoding="utf-8",
    sep=",",
    quoting=csv.QUOTE_MINIMAL,
    engine="python",
    on_bad_lines="skip"  # pandas >= 1.3.0
)

# 2. Nur relevante Spalten behalten und Label anpassen
df = df[["entry_text", "entry_label"]].dropna()
df["entry_label"] = df["entry_label"].astype(int) - 1  # Skala 1–7 → 0–6

# 3. Stratifizierter Split mit Fallback für Einzelklassen
label_counts = df["entry_label"].value_counts()
multi_labels = label_counts[label_counts >= 2].index
single_labels = label_counts[label_counts == 1].index

# → split nur mit Klassen, die ≥ 2-mal vorkommen
df_multi = df[df["entry_label"].isin(multi_labels)]
train_multi, val_multi = train_test_split(
    df_multi,
    test_size=0.4,
    stratify=df_multi["entry_label"],
    random_state=42
)

# → alle Klassen mit nur 1 Eintrag ins Training
df_single = df[df["entry_label"].isin(single_labels)]

# → finaler Train- und Val-DataFrame
train_df = pd.concat([train_multi, df_single], ignore_index=True)
val_df = val_multi.reset_index(drop=True)

# 4. Huggingface Dataset konvertieren
train_dataset = Dataset.from_pandas(train_df)
val_dataset = Dataset.from_pandas(val_df)

# 5. Tokenizer laden
tokenizer = DistilBertTokenizerFast.from_pretrained("distilbert-base-uncased")

def tokenize(example):
    return tokenizer(example["entry_text"], truncation=True, padding="max_length")

train_dataset = train_dataset.map(tokenize, batched=True)
val_dataset = val_dataset.map(tokenize, batched=True)

# 6. Spalte umbenennen auf "labels"
train_dataset = train_dataset.rename_column("entry_label", "labels")
val_dataset = val_dataset.rename_column("entry_label", "labels")

# 7. Labels sicherstellen
def convert_labels_to_int(example):
    example["labels"] = int(example["labels"])
    return example

train_dataset = train_dataset.map(convert_labels_to_int)
val_dataset = val_dataset.map(convert_labels_to_int)

# 8. Format für PyTorch
train_dataset.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])
val_dataset.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])

# 9. Modell definieren
model = DistilBertForSequenceClassification.from_pretrained("distilbert-base-uncased", num_labels=7)

# 10. Trainingsargumente
training_args = TrainingArguments(
    output_dir="./sentiment_model_entry_level",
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

# 11. Trainer starten
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
)

# 12. Trainieren & Modell speichern
trainer.train()
trainer.save_model("./sentiment_model_entry_level")
