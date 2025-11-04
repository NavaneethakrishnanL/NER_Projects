# ---------------------------------------------------------------
# Automotive Fault NER - Complete Example
# Train a custom NER model to detect automotive faults and components
# ---------------------------------------------------------------

import spacy
from spacy.tokens import DocBin
from spacy.training import Example
import random
import os

# ---------------------------------------------------------------
# STEP 1: Define training data (sample synthetic examples)
# Replace this later with real annotated data or Label Studio export
# ---------------------------------------------------------------
TRAIN_DATA = [
    ("Engine overheating due to coolant leakage", {"entities": [(0, 6, "COMPONENT"), (7, 18, "FAULT_TYPE"), (27, 43, "CAUSE")]}),
    ("ABS sensor malfunction triggered brake warning", {"entities": [(0, 10, "COMPONENT"), (11, 22, "FAULT_TYPE"), (34, 48, "SYMPTOM")]}),
    ("Battery failed to start the car", {"entities": [(0, 7, "COMPONENT"), (8, 14, "FAULT_TYPE")]}),
    ("Coolant level low caused engine heating", {"entities": [(0, 14, "SYMPTOM"), (23, 29, "COMPONENT"), (30, 37, "FAULT_TYPE")]}),
    ("Replaced the faulty alternator", {"entities": [(16, 26, "COMPONENT"), (12, 15, "ACTION")]}),
    ("ECU software crash leading to communication failure", {"entities": [(0, 3, "COMPONENT"), (4, 21, "FAULT_TYPE"), (36, 59, "FAULT_TYPE")]}),
    ("Brake fluid leakage detected", {"entities": [(0, 11, "COMPONENT"), (12, 20, "FAULT_TYPE")]}),
]

# ---------------------------------------------------------------
# STEP 2: Create a blank English model and add NER pipeline
# ---------------------------------------------------------------
nlp = spacy.blank("en")
if "ner" not in nlp.pipe_names:
    ner = nlp.add_pipe("ner")
else:
    ner = nlp.get_pipe("ner")

# Add custom labels
labels = ["COMPONENT", "FAULT_TYPE", "CAUSE", "SYMPTOM", "ACTION"]
for label in labels:
    ner.add_label(label)

# ---------------------------------------------------------------
# STEP 3: Train the model
# ---------------------------------------------------------------
optimizer = nlp.initialize()

for epoch in range(50):  # Adjust epochs based on dataset size
    random.shuffle(TRAIN_DATA)
    losses = {}
    for text, annotations in TRAIN_DATA:
        doc = nlp.make_doc(text)
        example = Example.from_dict(doc, annotations)
        nlp.update([example], drop=0.2, losses=losses)
    print(f"Epoch {epoch+1}/50 - Losses: {losses}")

# ---------------------------------------------------------------
# STEP 4: Save the trained model
# ---------------------------------------------------------------
output_dir = "automotive_fault_ner"
os.makedirs(output_dir, exist_ok=True)
nlp.to_disk(output_dir)
print(f"\n✅ Model saved to: {output_dir}")

# ---------------------------------------------------------------
# STEP 5: Load the model and test on new data
# ---------------------------------------------------------------
nlp_custom = spacy.load(output_dir)

test_texts = [
    "The engine failed due to oil leakage",
    "ABS sensor malfunction triggered the warning light",
    "Coolant pump replaced after overheating issue",
    "Brake pad worn out and replaced",
]

print("\n🔍 Predictions:")
for text in test_texts:
    doc = nlp_custom(text)
    print(f"\n{text}")
    for ent in doc.ents:
        print(f" - {ent.text} → {ent.label_}")
