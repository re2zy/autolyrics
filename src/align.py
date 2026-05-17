"""
align.py
────────
Takes raw word-level timestamps from Whisper and groups them
into clean lyric lines (segments) based on natural pauses.

This is kept separate from transcribe.py so the grouping logic
can be tuned or swapped without touching the ML code.
"""


def group_into_lines(
    words: list[dict],
    pause_threshold: float = 1.0,
    max_words_per_line: int = 12,
) -> list[dict]:
    """
    Group word-level timestamps into lyric lines.

    A new line is started when EITHER:
      - the silence gap between two words exceeds `pause_threshold` seconds, OR
      - the current line already has `max_words_per_line` words.

    Parameters
    ----------
    words : list of {"word": str, "start": float|None, "end": float|None}
    pause_threshold   : seconds of silence that triggers a line break (default 1.0)
    max_words_per_line: hard cap on words per line (default 12)

    Returns
    -------
    list of {"text": str, "start": float|None, "end": float|None}
    """
    if not words:
        return []

    segments: list[dict] = []
    current:  list[dict] = [words[0]]

    for word in words[1:]:
        prev_end   = current[-1]["end"]
        curr_start = word["start"]

        gap = (
            curr_start - prev_end
            if (prev_end is not None and curr_start is not None)
            else 0.0
        )

        if gap > pause_threshold or len(current) >= max_words_per_line:
            segments.append(_make_segment(current))
            current = [word]
        else:
            current.append(word)

    if current:
        segments.append(_make_segment(current))

    return segments


def _make_segment(words: list[dict]) -> dict:
    return {
        "text":  " ".join(w["word"] for w in words).strip(),
        "start": words[0]["start"],
        "end":   words[-1]["end"],
    }


# ── Utility ───────────────────────────────────────────────────────────────────

def format_time(seconds: float | None) -> str:
    """Format seconds as MM:SS.mmm for display."""
    if seconds is None:
        return "??:??.???"
    m = int(seconds // 60)
    s = seconds % 60
    return f"{m:02d}:{s:06.3f}"


def print_synced_lyrics(segments: list[dict], title: str = "") -> None:
    """Pretty-print synced lyric lines to the terminal."""
    bar = "─" * 56
    print(f"\n{bar}")
    if title:
        print(f"  🎵  {title}")
        print(bar)
    for seg in segments:
        ts = format_time(seg["start"])
        print(f"  [{ts}]  {seg['text']}")
    print(f"{bar}\n")