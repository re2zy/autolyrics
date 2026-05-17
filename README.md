# AutoLyrics 🎵

Upload any song and get back **time-synced lyrics** that highlight in real time as the song plays — like karaoke, powered by OpenAI Whisper.

![Python](https://img.shields.io/badge/python-3.13-blue) ![FastAPI](https://img.shields.io/badge/FastAPI-0.110-green) ![Whisper](https://img.shields.io/badge/Whisper-small-orange)

---

## What it does

- 🎤 Transcribes lyrics from any audio file using OpenAI Whisper
- ⏱️ Returns accurate timestamps for each lyric line
- 🎶 Highlights the current line as the song plays
- 🖱️ Click any line to jump to that point in the song

---

## Project Structure

```
autolyrics/
├── data/data/
│   └── test_song.webm          ← test audio file
├── src/
│   ├── transcribe.py           ← audio loading + Whisper transcription
│   └── align.py                ← groups words into lyric lines
├── api/
│   ├── main.py                 ← FastAPI backend
│   └── schemas.py              ← API response models
├── frontend/
│   └── index.html              ← karaoke UI
├── first_test.py               ← smoke test (run this first)
└── requirements.txt
```

---

## Setup

### Prerequisites
- Python 3.9+
- ffmpeg installed and on your PATH
  - macOS: `brew install ffmpeg`
  - Ubuntu: `sudo apt install ffmpeg`
  - Windows: Download from https://ffmpeg.org/download.html and add to PATH

### Installation

```bash
# 1. Clone the repo
git clone https://github.com/re2zy/autolyrics.git
cd autolyrics

# 2. Create and activate a virtual environment
python -m venv venv

# Windows
venv\Scripts\activate
# macOS/Linux
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt
```

---

## How to Use

### Step 1 — Verify everything works
Run the smoke test first. This downloads the Whisper model (~250MB on first run) and transcribes the test song:

```bash
python first_test.py
```

Expected output:
```
[00:01.200]  I dive into frozen waves
[00:05.400]  where the past comes back to life
...
```

You can also test with your own audio file:
```bash
python first_test.py --audio "path/to/your/song.mp3"
```

### Step 2 — Start the API

```bash
python -m uvicorn api.main:app --reload --port 8000
```

Keep this terminal open. The API runs at `http://localhost:8000`.

### Step 3 — Open the frontend

Option A — Open via browser directly:
```
http://localhost:8000
```

Option B — Use VS Code Live Server extension:
- Right-click `frontend/index.html` → Open with Live Server
- Make sure the API is running on port 8000

### Step 4 — Upload and transcribe
1. Click the upload area or drag and drop an audio file
2. Supported formats: **mp3, wav, webm, flac, m4a, ogg**
3. Click **TRANSCRIBE**
4. Wait (~30–60 seconds depending on song length)
5. Lyrics appear with timestamps — press play and watch them sync!

---

## API

### `POST /transcribe`
Upload an audio file, receive time-synced lyrics as JSON.

**Request:** `multipart/form-data` with field `file`

**Response:**
```json
{
  "full_text": "I dive into frozen waves...",
  "segments": [
    {"text": "I dive into frozen waves", "start": 1.2, "end": 4.8},
    {"text": "where the past comes back to life", "start": 4.8, "end": 7.2}
  ],
  "words": [
    {"word": "I dive into frozen waves", "start": 1.2, "end": 4.8}
  ]
}
```

**Interactive API docs:** http://localhost:8000/docs

---

## Tuning

| Parameter | File | Default | Effect |
|---|---|---|---|
| `pause_threshold` | `src/align.py` | `1.0s` | Increase for longer lines |
| `max_words_per_line` | `src/align.py` | `12` | Hard cap on words per line |
| `model_name` | `src/transcribe.py` | `whisper-small` | Swap to `whisper-large-v3` for better accuracy |

---

## Tech Stack

- **[OpenAI Whisper](https://github.com/openai/whisper)** — speech recognition + timestamps
- **[HuggingFace Transformers](https://huggingface.co/docs/transformers)** — Whisper model loading
- **[FastAPI](https://fastapi.tiangolo.com/)** — REST API backend
- **[ffmpeg](https://ffmpeg.org/)** — audio decoding