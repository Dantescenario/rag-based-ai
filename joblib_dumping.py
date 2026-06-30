import pandas as pd
import joblib
import ast

df = pd.read_csv("embedded_chunks.csv")

# Convert string representations back to Python lists
df["embedding"] = df["embedding"].apply(ast.literal_eval)

print(type(df["embedding"][0]))  # Should print list

joblib.dump(df, "embeddings.joblib")

print("Saved embeddings.joblib")