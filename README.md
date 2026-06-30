# RAG-Based AI Lecture Assistant

This project builds a retrieval-augmented generation (RAG) system for lecture content. It takes lecture videos or audio files, transcribes them, chunks the transcript, generates embeddings, and allows questions to be answered from the retrieved lecture context.

## What this project does

The workflow is:

1. Convert lecture videos to audio
2. Transcribe the audio into text
3. Split the transcript into chunks
4. Generate embeddings for each chunk
5. Retrieve the most relevant chunks for a user question
6. Use an LLM to answer based only on the retrieved context

## Project structure

- `video_to_mp3.py` - converts video files in `videos/` into MP3 audio files in `audios/`
- `speech_to_text.py` - transcribes a single audio file into a transcript text file
- `mp3_to_json.py` - transcribes all audio files and saves chunked JSON data in `jsons/`
- `pre_process_json.py` - creates embeddings from the JSON chunk files and saves `embedded_chunks.csv` and `embeddings.joblib`
- `process_incoming.py` - accepts a user question, retrieves relevant chunks, and builds a prompt for the LLM
- `prompt.txt` / `response.txt` - sample prompt and output files

## Requirements

Make sure the following are installed and available:

- Python 3.9+
- FFmpeg
- Ollama
- CUDA-enabled GPU (recommended for Whisper)

### Python packages

Install the required Python packages with:

```bash
pip install requests pandas joblib scikit-learn numpy openai-whisper
```

### Ollama models

This project expects Ollama to be running locally with at least these models available:

- `bge-m3` for embeddings
- `llama3.2` for text generation

Start Ollama and pull the models if needed:

```bash
ollama pull bge-m3
ollama pull llama3.2
```

## Setup

1. Place your lecture videos in the `videos/` folder.
2. Make sure the audio files are stored in `audios/` if you are working with existing audio.
3. Create the required folders if they do not exist:

```bash
mkdir videos audios jsons transcripts
```

## Usage

### 1. Convert videos to audio

```bash
python video_to_mp3.py
```

### 2. Transcribe one file

```bash
python speech_to_text.py
```

### 3. Transcribe all audio files and create chunked JSON

```bash
python mp3_to_json.py
```

### 4. Generate embeddings

```bash
python pre_process_json.py
```

This generates:

- `embedded_chunks.csv`
- `embeddings.joblib`

### 5. Ask questions about the lecture content

```bash
python process_incoming.py
```

You will be prompted to enter a question, and the script will retrieve and rank relevant lecture chunks before generating an answer.

## Notes

- Large media files such as videos and audio are intentionally ignored by Git in this repository to keep the project lightweight.
- The transcription and embedding steps can be slow, especially on larger lecture files.
- The project currently assumes a local setup and uses localhost endpoints for Ollama.

## Example workflow

```bash
python video_to_mp3.py
python mp3_to_json.py
python pre_process_json.py
python process_incoming.py
```

## License

This project is for educational and personal use.
