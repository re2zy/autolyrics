"""
transcribe.py
─────────────
Loads audio and runs Whisper to produce proper segment-level timestamps.

Uses Whisper's native long-form transcription which internally handles
chunking and produces accurate timestamps per phrase/segment.
"""

import os
import subprocess
from io import BytesIO

import numpy as np
import soundfile as sf
import torch
from transformers import WhisperProcessor, WhisperForConditionalGeneration


# ── Audio Loading ─────────────────────────────────────────────────────────────

def load_audio(path: str, target_sr: int = 16000):
    """
    Decode any ffmpeg-supported audio file to a mono float32 numpy array.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Audio file not found: {path}")

    command = [
        "ffmpeg", "-hide_banner", "-loglevel", "error",
        "-i", path,
        "-ac", "1",
        "-ar", str(target_sr),
        "-f", "wav", "pipe:1",
    ]

    try:
        result = subprocess.run(command, capture_output=True, check=True)
    except FileNotFoundError as exc:
        raise RuntimeError(
            "FFmpeg not found. Install it and ensure `ffmpeg` is on your PATH."
        ) from exc
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(
            f"FFmpeg failed: {exc.stderr.decode('utf-8', errors='replace')}"
        ) from exc

    audio, sr = sf.read(BytesIO(result.stdout), dtype="float32")

    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)

    return audio, sr


# ── Whisper Transcription ─────────────────────────────────────────────────────

def transcribe(
    audio: np.ndarray,
    sample_rate: int,
    model_name: str = "openai/whisper-small",
):
    """
    Transcribe a full audio array using Whisper's native long-form transcription.

    Whisper processes the audio in 30s chunks internally and returns
    properly timestamped segments — one per phrase/line.

    Returns
    -------
    {
        "full_text": "complete transcript ...",
        "words": [
            {"word": "I dive into frozen waves", "start": 0.48, "end": 3.12},
            {"word": "where the past comes back to life", "start": 3.12, "end": 5.80},
            ...
        ]
    }
    """
    print(f"  Loading Whisper ({model_name})...")
    processor = WhisperProcessor.from_pretrained(model_name)
    model     = WhisperForConditionalGeneration.from_pretrained(model_name)
    model.eval()

    duration = len(audio) / sample_rate
    print(f"  Audio duration: {duration:.1f}s")
    print("  Running transcription (this uses Whisper's built-in long-form handling)...")

    # Pad/trim audio to 30s chunks for the feature extractor
    # We process the full audio at once — Whisper handles the rest internally
    inputs = processor(
        audio,
        sampling_rate=sample_rate,
        return_tensors="pt",
        truncation=False,           # don't cut off at 30s
        padding="longest",
        return_attention_mask=True,
    )

    with torch.no_grad():
        outputs = model.generate(
            inputs["input_features"],
            attention_mask=inputs.get("attention_mask"),
            language="en",
            task="transcribe",
            return_timestamps=True,     # segment-level timestamps
            condition_on_prev_tokens=True,
        )

    # Decode with timestamps
    # This returns a list of segments: {"text": "...", "timestamp": (start, end)}
    result = processor.tokenizer.decode(
        outputs[0].tolist(),
        decode_with_timestamps=True,
        output_offsets=True,
    )

    # result is a dict with "text" and "offsets"
    # offsets = [{"text": "...", "timestamp": (start, end)}, ...]
    offsets  = result.get("offsets", [])
    full_text = result.get("text", "").strip()

    words = []
    for seg in offsets:
        text = seg.get("text", "").strip()
        ts   = seg.get("timestamp", (None, None))
        if not text:
            continue

        start = round(float(ts[0]), 3) if ts[0] is not None else None
        end   = round(float(ts[1]), 3) if ts[1] is not None else None

        words.append({
            "word":  text,
            "start": start,
            "end":   end,
        })

    # Fallback if offsets came back empty
    if not words and full_text:
        words = [{"word": full_text, "start": 0.0, "end": round(duration, 3)}]

    return {
        "full_text": full_text,
        "words":     words,
    }