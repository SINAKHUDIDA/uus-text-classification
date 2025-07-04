import pandas as pd
from datasets import Dataset
from transformers import DistilBertTokenizerFast
from sklearn.model_selection import train_test_split

print("Step 1: Loading CSV...")
try:
    df = pd.read_csv("dataset/my_sentence_labeling.csv")
    print(f"✓ CSV loaded successfully. Shape: {df.shape}")
    print(f"Columns: {df.columns.tolist()}")
    print(f"First few rows:")
    print(df.head())
except Exception as e:
    print(f"✗ Error loading CSV: {e}")
    exit()

print("\nStep 2: Processing data...")
try:
    df = df[["sentence", "sentence_label"]].dropna()
    print(f"✓ After filtering: {df.shape}")
    print(f"Label distribution: {df['sentence_label'].value_counts().sort_index()}")
    
    df["sentence_label"] = df["sentence_label"] - 1
    print(f"Labels after -1: {df['sentence_label'].unique()}")
except Exception as e:
    print(f"✗ Error processing data: {e}")
    exit()

print("\nStep 3: Train/test split...")
try:
    train_df, val_df = train_test_split(df, test_size=0.2, stratify=df["sentence_label"], random_state=42)
    print(f"✓ Train size: {len(train_df)}, Val size: {len(val_df)}")
except Exception as e:
    print(f"✗ Error in train/test split: {e}")
    exit()

print("\nStep 4: Creating datasets...")
try:
    train_dataset = Dataset.from_pandas(train_df)
    val_dataset = Dataset.from_pandas(val_df)
    print(f"✓ Datasets created successfully")
    print(f"Train dataset columns: {train_dataset.column_names}")
except Exception as e:
    print(f"✗ Error creating datasets: {e}")
    exit()

print("\nStep 5: Loading tokenizer...")
try:
    tokenizer = DistilBertTokenizerFast.from_pretrained("distilbert-base-uncased")
    print("✓ Tokenizer loaded successfully")
except Exception as e:
    print(f"✗ Error loading tokenizer: {e}")
    exit()

print("\n✓ All basic steps completed successfully!")
