"""
api/main.py
───────────
FastAPI backend for AutoLyrics.

Endpoints
─────────
POST /transcribe   — upload an audio file, get back synced lyrics JSON
GET  /health       — sanity check
GET  /             — serves frontend/index.html

Run locally:
    uvicorn api.main:app --reload --port 8000

Then open: http://localhost:8000
"""

import sys
import tempfile
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

# Make sure src/ and api/ imports resolve from repo root
sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.transcribe import load_audio, transcribe
from src.align import group_into_lines
from api.schemas import TranscribeResponse, Segment, Word

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT         = Path(__file__).resolve().parents[1]   # autolyrics/
FRONTEND_DIR = ROOT / "frontend"

# ── App ───────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="AutoLyrics API",
    description="Upload a song → get back time-synced lyrics.",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve everything in frontend/ as static files (CSS, JS, assets if any)
if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/", include_in_schema=False)
def serve_frontend():
    """Serve the karaoke UI at http://localhost:8000"""
    index = FRONTEND_DIR / "index.html"
    if not index.exists():
        raise HTTPException(status_code=404, detail="Frontend not found. Make sure frontend/index.html exists.")
    return FileResponse(str(index))


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/transcribe", response_model=TranscribeResponse)
async def transcribe_audio(file: UploadFile = File(...)):
    """
    Accept an audio file upload and return time-synced lyrics.
    Supported formats: webm, mp3, wav, flac, m4a, ogg (anything ffmpeg can decode).
    """
    allowed_types = {
        "audio/webm", "audio/mpeg", "audio/wav", "audio/x-wav",
        "audio/flac", "audio/ogg", "audio/mp4", "audio/x-m4a",
        "application/octet-stream",
    }
    if file.content_type not in allowed_types:
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported file type: {file.content_type}. Please upload an audio file.",
        )

    # ffmpeg needs a real file path, so save the upload to a temp file
    suffix = Path(file.filename).suffix or ".webm"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name

    try:
        audio, sample_rate = load_audio(tmp_path)
        result             = transcribe(audio, sample_rate)
        segments           = group_into_lines(result["words"])
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc))
    finally:
        Path(tmp_path).unlink(missing_ok=True)

    return TranscribeResponse(
        full_text=result["full_text"],
        segments=[Segment(**s) for s in segments],
        words=[Word(**w) for w in result["words"]],
    )