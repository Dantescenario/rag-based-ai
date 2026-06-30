import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import joblib
import requests


# --------------------------------------------------
# Embeddings
# --------------------------------------------------

def create_embedding(text_list):
    r = requests.post(
        "http://localhost:11434/api/embed",
        json={
            "model": "bge-m3",
            "input": text_list
        }
    )

    r.raise_for_status()

    return r.json()["embeddings"]


# --------------------------------------------------
# LLM
# --------------------------------------------------

def inference(prompt):
    r = requests.post(
        "http://localhost:11434/api/generate",
        json={
            "model": "llama3.2",
            "prompt": prompt,
            "stream": False
        }
    )

    r.raise_for_status()

    return r.json()["response"]


# --------------------------------------------------
# Time Formatter
# --------------------------------------------------

def format_time(seconds):
    seconds = int(seconds)

    hours = seconds // 3600
    minutes = (seconds % 3600) // 60
    secs = seconds % 60

    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


# --------------------------------------------------
# Load Data
# --------------------------------------------------

print("Loading embeddings...")

df = joblib.load("embeddings.joblib")

incoming_query = input("Ask a Question: ")

query_lower = incoming_query.lower()

# --------------------------------------------------
# Query Embedding
# --------------------------------------------------

question_embedding = create_embedding(
    [incoming_query]
)[0]

# --------------------------------------------------
# Similarity Search
# --------------------------------------------------

similarities = cosine_similarity(
    np.vstack(df["embedding"]),
    [question_embedding]
).flatten()

# --------------------------------------------------
# Metadata Boosting
# --------------------------------------------------

for i in range(len(df)):

    title = str(df.iloc[i]["title"]).lower()

    if "scratch" in query_lower and "scratch" in title:
        similarities[i] += 0.30

    if "python" in query_lower and "python" in title:
        similarities[i] += 0.30

    if "algorithm" in query_lower and "algorithm" in title:
        similarities[i] += 0.30

    if "algorithms" in query_lower and "algorithm" in title:
        similarities[i] += 0.30

    if query_lower.strip() == "c" and title == "c":
        similarities[i] += 0.30

# --------------------------------------------------
# Top Results
# --------------------------------------------------

TOP_RESULTS = 10

top_indices = similarities.argsort()[::-1][:TOP_RESULTS]

# --------------------------------------------------
# Identify Best Lecture by Aggregating Scores
# --------------------------------------------------

lecture_scores = {}

for idx in top_indices:
    lec_num = df.iloc[idx]["number"]
    
    if lec_num not in lecture_scores:
        lecture_scores[lec_num] = {"total": 0, "count": 0, "indices": []}
    
    lecture_scores[lec_num]["total"] += similarities[idx]
    lecture_scores[lec_num]["count"] += 1
    lecture_scores[lec_num]["indices"].append(idx)

# Calculate average score per lecture
lecture_avg_scores = {
    lec: scores["total"] / scores["count"]
    for lec, scores in lecture_scores.items()
}

# Get best lecture by average score
best_lecture_num = max(lecture_avg_scores, key=lecture_avg_scores.get)
best_lecture_indices = lecture_scores[best_lecture_num]["indices"]

# --------------------------------------------------
# Expand Context: Include neighbors of top chunks from best lecture
# --------------------------------------------------

expanded_indices = set()

for idx in best_lecture_indices:
    expanded_indices.update([
        idx - 1,
        idx,
        idx + 1
    ])

expanded_indices = sorted([
    i for i in expanded_indices
    if 0 <= i < len(df) and df.iloc[i]["number"] == best_lecture_num
])

retrieved_df = df.iloc[expanded_indices].copy()

# --------------------------------------------------
# Sort retrieved chunks by similarity for better context
# --------------------------------------------------

retrieved_df["similarity"] = similarities[expanded_indices]
retrieved_df = retrieved_df.sort_values("similarity", ascending=False)

# --------------------------------------------------
# Debug Output
# --------------------------------------------------

print("\nTop Matching Lectures:\n")

for lec_num in sorted(lecture_avg_scores.keys(), 
                      key=lambda x: lecture_avg_scores[x], 
                      reverse=True):
    avg_score = lecture_avg_scores[lec_num]
    count = lecture_scores[lec_num]["count"]
    title = df[df["number"] == lec_num].iloc[0]["title"]
    print(f"Lecture {lec_num} ({title}): Avg Score={avg_score:.3f} ({count} chunks)")

print(f"\nRetrieved Chunks from Lecture {best_lecture_num}:\n")

for idx in best_lecture_indices[:5]:

    row = df.iloc[idx]

    print(
        f"  {format_time(row['start'])} -> "
        f"{format_time(row['end'])} | "
        f"Score={similarities[idx]:.3f}"
    )

# --------------------------------------------------
# Best Chunk for Timestamp Reference
# --------------------------------------------------

best_chunk = df.iloc[best_lecture_indices[0]]

lecture_number = best_chunk["number"]
lecture_title = best_chunk["title"]

timestamp_start = format_time(best_chunk["start"])
timestamp_end = format_time(best_chunk["end"])

# --------------------------------------------------
# Context For LLM
# --------------------------------------------------

# Build context from best lecture's chunks, ranked by similarity
top_context_chunks = retrieved_df.head(5)  # Top 5 most similar chunks

context = "\n---\n".join(
    top_context_chunks["text"].tolist()
)

prompt = f"""
You are a CS50 teaching assistant.

You must answer ONLY using the context below from Lecture {lecture_number} ({lecture_title}).

Context:
{context}

Question:
{incoming_query}

Rules:
- Use ONLY information explicitly present in the context.
- Start your answer by mentioning it's from "Lecture {lecture_number} ({lecture_title})".
- Do NOT use outside knowledge.
- Do NOT explain beyond the context.
- Do NOT assume or infer missing information.
- If the context does not contain the answer, reply exactly:
  "The retrieved lecture material does not contain enough information."

- Keep the answer under 100 words.
""".strip()

with open("prompt.txt", "w", encoding="utf-8") as f:
    f.write(prompt)

# --------------------------------------------------
# Generate Answer
# --------------------------------------------------

answer = inference(prompt)

# --------------------------------------------------
# Final Output
# --------------------------------------------------

print("\n" + "=" * 50)

print(f"\nLecture: {lecture_number} ({lecture_title})")
print(
    f"Timestamp: {timestamp_start} - {timestamp_end}"
)

print("\nExplanation:\n")
print(answer)

# --------------------------------------------------
# Save Response
# --------------------------------------------------

with open(
    "response.txt",
    "w",
    encoding="utf-8"
) as f:

    f.write(
        f"Lecture: {lecture_number} ({lecture_title})\n"
        f"Timestamp: {timestamp_start} - {timestamp_end}\n\n"
        f"{answer}"
    )