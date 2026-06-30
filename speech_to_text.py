import os
import whisper
import time

print("Loading model...")
model = whisper.load_model("base").to("cuda")

print("Starting transcription...")
start = time.time()

result = model.transcribe(
    "audios/0_scratch.mp3",
    language="en",
    task="translate"
)

print(f"Transcription finished in {(time.time()-start)/60:.2f} minutes")

os.makedirs("transcripts", exist_ok=True)

with open("transcripts/lecture0.txt", "w", encoding="utf-8") as f:
    for segment in result["segments"]:
        f.write(
            f"[{segment['start']:.2f} - {segment['end']:.2f}] {segment['text']}\n"
        )

print("Transcript saved!")