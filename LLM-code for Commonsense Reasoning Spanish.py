
import os
import pandas as pd
from tqdm import tqdm
from openai import OpenAI

# ---------------------------
# Load OpenAI API Key Securely
# ---------------------------
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

if client.api_key is None:
    raise ValueError("Please set the OPENAI_API_KEY environment variable.")

# ---------------------------
# Load Dataset
# ---------------------------
df = pd.read_excel("data/latinogrande_winogrande_processed.xlsx")
df['label'] = df['label'].astype(int)
df = df[df['text'].notnull()]

# ---------------------------
# Create Sentence Pairs
# ---------------------------
pair_data = []
flat_data = []

for i in range(0, len(df), 2):
    if i + 1 < len(df):
        t1 = df.iloc[i]['text']
        t2 = df.iloc[i+1]['text']
        l1 = df.iloc[i]['label']
        l2 = df.iloc[i+1]['label']

        pair_data.append({
            'text1': t1,
            'text2': t2,
            'correct_option': 0 if l1 == 1 else 1
        })

        flat_data.append({'text': t1, 'label': l1})
        flat_data.append({'text': t2, 'label': l2})

pair_df = pd.DataFrame(pair_data)
flat_df = pd.DataFrame(flat_data)

# ---------------------------
# Few-Shot Examples
# ---------------------------
few_shot_examples = [
    {"text": "El GPS y el mapa me ayudaron a navegar a casa. Me perdí cuando el GPS se volteó.", "label": 1},
    {"text": "El GPS y el mapa me ayudaron a navegar a casa. Me perdí cuando el mapa se apagó.", "label": 0},
]

# ---------------------------
# Flat Classification
# ---------------------------
def classify_flat(text):
    prompt = "Classify the sentence as 1 (correct) or 0 (incorrect).\n\n"
    for example in few_shot_examples:
        prompt += f"Sentence: {example['text']}\nLabel: {example['label']}\n\n"
    prompt += f"Sentence: {text}\nAnswer:"

    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": "You are a binary classifier."},
                {"role": "user", "content": prompt}
            ],
            temperature=0
        )
        reply = response.choices[0].message.content.strip()
        return int(reply[0]) if reply[0] in ["0", "1"] else -1
    except Exception as e:
        print("Error:", e)
        return -1

# ---------------------------
# Evaluation
# ---------------------------
flat_preds = []
correct = 0

for _, row in tqdm(flat_df.iterrows(), total=len(flat_df)):
    pred = classify_flat(row["text"])
    flat_preds.append(pred)
    if pred == row["label"]:
        correct += 1

accuracy = correct / len(flat_df)
print(f"Flat Accuracy: {accuracy:.4f}")

flat_df["gpt_prediction"] = flat_preds
flat_df.to_excel("GPT_Flat_Results.xlsx", index=False)
