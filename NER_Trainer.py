import spacy
from spacy.training import Example
import json

with open("auto_labeled_train_data.json") as f:
    TRAIN_DATA = json.load(f)

nlp = spacy.blank("en")
ner = nlp.add_pipe("ner")

for _, ann in TRAIN_DATA:
    for ent in ann["entities"]:
        ner.add_label(ent[2])

optimizer = nlp.begin_training()
for epoch in range(20):
    losses = {}
    for text, ann in TRAIN_DATA:
        doc = nlp.make_doc(text)
        example = Example.from_dict(doc, ann)
        nlp.update([example], drop=0.2, losses=losses)
    print(f"Epoch {epoch} - Losses: {losses}")

nlp.to_disk("auto_ner_model")
print("✅ Model trained and saved as auto_ner_model")
