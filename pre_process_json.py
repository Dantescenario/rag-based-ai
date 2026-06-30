import requests
import os
import json
import pandas as pd
import joblib

OLLAMA_URL = "http://localhost:11434/api/embed"
MODEL_NAME = "bge-m3"


def create_embedding(text_list):
    r = requests.post(
        OLLAMA_URL,
        json={
            "model": MODEL_NAME,
            "input": text_list
        }
    )

    if r.status_code != 200:
        print(f"Status: {r.status_code}")
        print(f"Response: {r.text}")
        raise Exception("Embedding API failed")

    data = r.json()

    if "embeddings" not in data:
        print(data)
        raise Exception("No embeddings found in response")

    return data["embeddings"]


jsons = sorted(os.listdir("jsons"))

my_dicts = []
chunk_id = 0

BATCH_SIZE = 20

for json_file in jsons:

    print(f"\nProcessing {json_file}")

    with open(f"jsons/{json_file}", "r", encoding="utf-8") as f:
        content = json.load(f)

    texts = [chunk["text"] for chunk in content["chunks"]]

    print("\nFIRST CHUNK:")
    print(texts[0][:500])
    print("-" * 50)

    print(f"Total Chunks: {len(texts)}")

    embeddings = []

    for start in range(0, len(texts), BATCH_SIZE):

        batch = texts[start:start + BATCH_SIZE]

        try:
            batch_embeddings = create_embedding(batch)
            embeddings.extend(batch_embeddings)

            print(
                f"Processed {min(start + BATCH_SIZE, len(texts))}/{len(texts)} chunks"
            )

        except Exception as e:
            print(f"Error in batch {start}: {e}")
            continue

    print(f"Embeddings Generated: {len(embeddings)}")

    for i, chunk in enumerate(content["chunks"]):

        if i >= len(embeddings):
            print(f"Skipping chunk {i} (no embedding)")
            continue

        chunk["chunk_id"] = chunk_id
        chunk["embedding"] = embeddings[i]

        chunk_id += 1
        my_dicts.append(chunk)

df = pd.DataFrame.from_records(my_dicts)

print("\nFinal DataFrame Shape:")
print(df.shape)

df.to_csv("embedded_chunks.csv", index=False)

joblib.dump(df, 'embeddings.joblib')

print("\nSaved to embedded_chunks.csv")