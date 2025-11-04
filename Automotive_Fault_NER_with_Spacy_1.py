import json
import pandas as pd
from llama_cpp import Llama
from tqdm import tqdm

# 🔹 Load your local model (you can replace the model path)
llm = Llama(model_path="models/TinyLlama-1.1B-chat.gguf")

# 🔹 Load your dataset
df = pd.read_csv("fault_data.csv")

# 🔹 Function to prompt the LLM
def get_entities_from_llm(text):
    prompt = f"""
You are a tagging assistant for automotive fault descriptions.

Extract entities from the text and classify them into:
COMPONENT, SYMPTOM, FAULT_TYPE, VEHICLE_MODEL, CONDITION.

Return ONLY JSON in this format:
{{
  "entities": [{{"text": "...", "label": "..."}}]
}}

Text: "{text}"
    """
    output = llm(prompt, max_tokens=256)
    try:
        raw = output["choices"][0]["text"].strip()
        data = json.loads(raw)
        return data.get("entities", [])
    except Exception as e:
        print("Error parsing:", e)
        return []

# 🔹 Convert to spaCy format
def convert_to_spacy_format(text, entities):
    spans = []
    for e in entities:
        start = text.find(e["text"])
        if start != -1:
            end = start + len(e["text"])
            spans.append((start, end, e["label"]))
    return (text, {"entities": spans})

# 🔹 Process all records
TRAIN_DATA = []
for _, row in tqdm(df.iterrows(), total=len(df)):
    entities = get_entities_from_llm(row["text"])
    TRAIN_DATA.append(convert_to_spacy_format(row["text"], entities))

# 🔹 Save training data
with open("auto_labeled_train_data.json", "w") as f:
    json.dump(TRAIN_DATA, f, indent=2)

print("✅ Auto-labeling complete!")
print(f"{len(TRAIN_DATA)} samples saved to auto_labeled_train_data.json")
