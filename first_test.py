"""
first_test.py
─────────────
Quick end-to-end smoke test. Run this from the repo root to verify
the transcription pipeline works before starting the API.

Usage:
    python first_test.py
    python first_test.py --audio path/to/other_song.mp3
"""

import argparse
import json
from pathlib import Path

# Make sure src/ imports resolve from repo root
import sys
sys.path.append(str(Path(__file__).resolve().parent))

from src.transcribe import load_audio, transcribe
from src.align import group_into_lines, print_synced_lyrics


def main(audio_path: str) -> None:
    print("=" * 56)
    print("  AutoLyrics — smoke test")
    print("=" * 56)

    # 1. Load audio
    print(f"\n[1/3] Loading audio: {audio_path}")
    audio, sample_rate = load_audio(audio_path)
    duration = len(audio) / sample_rate
    print(f"      Duration: {duration:.1f}s  |  Sample rate: {sample_rate} Hz")

    # 2. Transcribe
    print("\n[2/3] Transcribing with Whisper…")
    result = transcribe(audio, sample_rate)
    print(f"      Got {len(result['words'])} words")

    # 3. Group into lines
    print("\n[3/3] Grouping into lyric lines…")
    segments = group_into_lines(result["words"])

    # Print to terminal
    print_synced_lyrics(segments, title="AutoLyrics output")

    # Save JSON for inspection
    out = {
        "full_text": result["full_text"],
        "segments":  segments,
        "words":     result["words"],
    }
    out_path = Path(__file__).parent / "outputs" / "lyrics_output.json"
    out_path.parent.mkdir(exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"Saved full output → {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AutoLyrics smoke test")
    default_audio = str(
        Path(__file__).resolve().parent / "data" / "data" / "test_song.webm"
    )
    parser.add_argument(
        "--audio", default=default_audio,
        help="Path to audio file (default: data/data/test_song.webm)"
    )
    args = parser.parse_args()
    main(args.audio)