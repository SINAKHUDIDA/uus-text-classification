readme: trainingsdaten

Die Trainingsdaten liegen als csv-file vor, die Daten sind also kommagetrennt. Anbei kurze Erläuterungen zu den einzelnen Spalten:

ratings: die ratings wurden auf einer Skala von 1 bis 6 vorgenommen, 1 = auf keinen small talk, 6 = auf jeden Fall small talk.

ratings_binary: binarisierte ratings, 0 = kein small talk, 1 = small talk

current_timestamp: timestamp des annotation items

annotation_item: die Äußerung, die von den Annotatoren bewertet worden ist.

preceding_timestamp: timestamp der vorangegangenen Äußerung

preceding_utterance: vorangegangene Äußerung, diese wurde nicht bewertet, sondern dient nur dazu, kontextuelle Informationen zu liefern.

following_timestamp: timestamp der folgenden Äußerung

following_utterance: folgende Äußerung, diese wurde nicht bewertet, sondern dient nur dazu, kontextuelle Informationen zu liefern.

speaker: anonymisierter tag, der den jeweiligen Sprecher bezeichnet

gender: Geschlecht des speakers

role: Rolle des speakers (Mitarbeiter vs. Kunde)

ratings_3 und ratings_3_binary enthalten nur 2000 annotierte items, für die übrigen items sind Platzhalter (strings) eingefügt. Beachtet dies beim preprocessing, da euer code sonst Fehlermeldungen produzieren wird.