import json
import whisper
import os

print("Loading Whisper model...")
model = whisper.load_model("base").to("cuda")

os.makedirs("jsons", exist_ok=True)

audios = os.listdir("audios")

# Settings
MAX_DURATION = 90      # seconds per chunk
OVERLAP_SECONDS = 15   # seconds overlap

for audio in audios:

    number, title = audio.replace(".mp3", "").split("_", 1)

    print(f"\nProcessing: {audio}")

    result = model.transcribe(
        f"audios/{audio}",
        language="en",
        
    )

    segments = result["segments"]

    chunks = []

    current_segments = []
    current_start = None

    for segment in segments:

        if current_start is None:
            current_start = segment["start"]

        current_segments.append(segment)

        duration = current_segments[-1]["end"] - current_start

        if duration >= MAX_DURATION:

            chunk_text = " ".join(
                seg["text"].strip()
                for seg in current_segments
            )

            chunks.append({
                "number": int(number),
                "title": title,
                "start": current_segments[0]["start"],
                "end": current_segments[-1]["end"],
                "text": chunk_text
            })

            overlap_start = current_segments[-1]["end"] - OVERLAP_SECONDS

            overlap_segments = []

            for seg in current_segments:
                if seg["end"] >= overlap_start:
                    overlap_segments.append(seg)

            current_segments = overlap_segments

            if current_segments:
                current_start = current_segments[0]["start"]
            else:
                current_start = None

    # Save remaining text
    if current_segments:

        chunk_text = " ".join(
            seg["text"].strip()
            for seg in current_segments
        )

        chunks.append({
            "number": int(number),
            "title": title,
            "start": current_segments[0]["start"],
            "end": current_segments[-1]["end"],
            "text": chunk_text
        })

    output_data = {
        "chunks": chunks,
        "text": result["text"]
    }

    output_file = f"jsons/{audio}.json"

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(
            output_data,
            f,
            ensure_ascii=False,
            indent=4
        )

    print(f"Created {len(chunks)} chunks")
    print(f"Saved: {output_file}")

print("\nAll files processed successfully.")