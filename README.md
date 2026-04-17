# UnderstandUrself — Sentiment Classification (Prototype)

> ⚠️ This is an early-stage prototype for internal exploration only.  
> The production pipeline will use LLaMA with LoRA fine-tuning.

UnderstandUrself is an AI-powered mental health platform aimed at making psychotherapy more efficient. This repository contains a preliminary text classification experiment using DistilBERT to validate the general approach of sentiment analysis on therapy-related journal/diary entries before moving to the full model architecture.

---

## What This Is

A proof-of-concept fine-tuning pipeline that classifies therapy entries and individual sentences on a **7-point sentiment scale** (1 = very negative, 7 = very positive). It operates at two levels:

- **Sentence-level** — classifies individual sentences within an entry
- **Entry-level** — classifies a full diary/journal entry as a whole

This was built to get a first feel for the data, label distribution, and model behavior before committing to the production stack.

---

## Production Roadmap

| Stage         | Model                    | Status   |
| ------------- | ------------------------ | -------- |
| ✅ Prototype  | DistilBERT (this repo)   | Done     |
| 🔜 Production | LLaMA + LoRA fine-tuning | Upcoming |

---

## Project Structure

understandurself/
├── dataset/
│ ├── my_sentence_labeling.csv # Labeled sentences (training)
│ ├── training_data/
│ │ └── my_entries_labeling.csv # Labeled entries (training)
│ └── evaluation_data/
│ ├── sentences_test.csv # Sentence-level test data
│ └── entry_test.csv # Entry-level test data
├── sentiment_model/ # Trained sentence-level model
├── sentiment_model_entry_level/ # Trained entry-level model
├── train_sentence.py # Fine-tune on sentence data
├── train_entry.py # Fine-tune on entry data
├── evaluate.py # Run inference & evaluation
├── split_sentences.py # Split entries into sentences
└── plot_training.py # Visualize training metrics

---

## Requirements

- Python 3.8+
- PyTorch
- Hugging Face `transformers` and `datasets`
- `scikit-learn`, `pandas`, `nltk`, `matplotlib`

```bash
pip install torch transformers datasets scikit-learn pandas nltk matplotlib
```

---

## Data Format

### Sentence-level CSV

| sentence                   | sentence_label |
| -------------------------- | -------------- |
| I felt really tired today. | 2              |

### Entry-level CSV

| entry_text                | entry_label |
| ------------------------- | ----------- |
| Today was overwhelming... | 3           |

Labels are integers from **1–7**, mapped internally to 0–6 during training.

---

## Usage

```bash
# 1. Split entries into individual sentences
python split_sentences.py

# 2. Train sentence-level model
python train_sentence.py

# 3. Train entry-level model
python train_entry.py

# 4. Run inference on test data
python evaluate.py

# 5. Plot training curves
python plot_training.py
```

---

## Model Details

| Setting              | Value                           |
| -------------------- | ------------------------------- |
| Base model           | `distilbert-base-uncased`       |
| Task                 | 7-class sequence classification |
| Epochs               | 5                               |
| Batch size           | 8                               |
| Best model selection | Lowest validation loss          |

---

## Notes

- All data involves sensitive mental health content — handle with appropriate care and anonymization.
- This prototype uses German-language entries in some places (NLTK German tokenizer); the production model will need to account for multilingual support.
- Dataset is private and not included in this repository.
