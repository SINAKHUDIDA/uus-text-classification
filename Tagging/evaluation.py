import pandas as pd
from transformers import pipeline
from sklearn.metrics import classification_report


# Einstellungen
sentence_model_path = "./sentiment_model"  # Für Satz-Level Klassifikation
entry_model_path = "./sentiment_model_entry_level"  # Für Entry-Level Klassifikation
sent_path = "dataset/evaluation_data/sentences_test.csv"
entry_path = "dataset/evaluation_data/entry_test.csv"


# Modelle laden (mit explizitem Tokenizer)
sentence_clf = pipeline("text-classification", 
                       model=sentence_model_path, 
                       tokenizer="distilbert-base-uncased")  # Original tokenizer verwenden
entry_clf = pipeline("text-classification", 
                    model=entry_model_path, 
                    tokenizer="distilbert-base-uncased")  # Original tokenizer verwenden

# 🔹 Hilfsfunktion für Label-Mapping (optional, je nach Modelloutput)
label_map = {
    "LABEL_0": "1", "LABEL_1": "2", "LABEL_2": "3",
    "LABEL_3": "4", "LABEL_4": "5", "LABEL_5": "6", "LABEL_6": "7"
}
def map_label(raw):
    return label_map.get(raw, raw)


# 🔹 Satz-Level Vorhersagen (ohne Labels für Evaluation)
df_sent = pd.read_csv(sent_path)
texts_sent = df_sent["sentence"].tolist()

print("🔹 Vorhersagen auf Satz-Ebene:")
for i, text in enumerate(texts_sent[:10]):  # Zeige nur erste 10
    pred = sentence_clf(text)[0]
    predicted_label = map_label(pred["label"])
    confidence = pred["score"]
    print(f"Satz {i+1}: '{text[:50]}...' → Label: {predicted_label} (Konfidenz: {confidence:.3f})")

print(f"\n✅ Insgesamt {len(texts_sent)} Sätze verarbeitet")


# 🔹 Entry-Level Vorhersagen (ohne Labels für Evaluation)  
df_entry = pd.read_csv(entry_path, quotechar='"', engine='python', on_bad_lines='skip')
texts_entry = df_entry["entry_text"].tolist()

print("\n🔹 Vorhersagen auf Entry-Ebene:")
for i, text in enumerate(texts_entry):
    if pd.isna(text) or not text or not text.strip():
        print(f"Entry {i+1}: [Leerer Text übersprungen]")
        continue
    try:
        pred = entry_clf(text)[0]
        predicted_label = map_label(pred["label"])
        confidence = pred["score"]
        # Zeige nur ersten Teil des Textes
        text_preview = str(text).replace('\n', ' ')[:100] + "..." if len(str(text)) > 100 else str(text)
        print(f"Entry {i+1}: '{text_preview}' → Label: {predicted_label} (Konfidenz: {confidence:.3f})")
    except Exception as e:
        print(f"Entry {i+1}: [Fehler bei Vorhersage: {str(e)[:50]}...]")

print(f"\n✅ Insgesamt {len(texts_entry)} Entries verarbeitet")
