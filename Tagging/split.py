import pandas as pd
from nltk.tokenize import sent_tokenize
import nltk
from nltk.tokenize.punkt import PunktSentenceTokenizer, PunktTrainer
import nltk.data


# NLTK-Tokenizer vorbereiten (nur beim ersten Mal nötig)
nltk.download('punkt')
nltk.download('punkt_tab')

def split_sentences(text: str):
    if not text or pd.isna(text):
        return []
    # Ensure text is a string
    text = str(text).strip()
    if not text:
        return []
    return sent_tokenize(text, language='german')

  # oder 'english' je nach Sprache

# CSV einlesen - handles multiline text entries properly
df = pd.read_csv('dataset/evaluation_data/entry_test.csv', sep=',', quotechar='"', skipinitialspace=True,
                 on_bad_lines='skip', engine='python')

# Neue Listen für alle Sätze, ihre IDs und Satznummern
all_sentences = []
original_ids = []
sentence_numbers = []

# Für jede Zeile in der CSV die Sätze extrahieren
for _, row in df.iterrows():
    sentences = split_sentences(row['entry_text'])
    all_sentences.extend(sentences)
    original_ids.extend([row['entry_id']] * len(sentences))
    # Satznummern für jeden Eintrag von 1 beginnend
    sentence_numbers.extend(list(range(1, len(sentences) + 1)))

# Neue CSV-Datei mit den Einzelsätzen schreiben
sentences_df = pd.DataFrame({
    'entry_id': original_ids,
    'sentence_number': sentence_numbers,
    'sentence': all_sentences,
    'sentence_label': [''] * len(all_sentences)  # Leere Labels zum späteren Ausfüllen
})

# CSV mit Anführungszeichen um alle Sätze schreiben
sentences_df.to_csv('dataset/evaluation_data/sentences_test.csv', index=False, quoting=1)  # quoting=1 bedeutet alle Felder werden in Anführungszeichen gesetzt

print(f"Successfully processed {len(df)} entries into {len(all_sentences)} sentences.")
print("Output saved to 'dataset/evaluation_data/sentences_test.csv'")
