"""
api/schemas.py
──────────────
Pydantic models for FastAPI request/response validation.
These define exactly what the /transcribe endpoint returns as JSON.
"""

from __future__ import annotations

from typing import List, Optional
from pydantic import BaseModel


class Word(BaseModel):
    word:  str
    start: Optional[float]
    end:   Optional[float]


class Segment(BaseModel):
    text:  str
    start: Optional[float]
    end:   Optional[float]


class TranscribeResponse(BaseModel):
    full_text: str
    segments:  List[Segment]   # lyric lines with timestamps
    words:     List[Word]      # individual word timestamps