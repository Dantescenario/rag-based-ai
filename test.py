import json

with open("jsons/0_scratch.mp3.json", "r", encoding="utf-8") as f:
    data = json.load(f)

print(data["chunks"][0]["text"])
print()
print(data["text"][:1000])