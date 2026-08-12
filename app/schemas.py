"""Request/response contracts for the API layer.

The two required fields — `session_id` and `response` — are named exactly as the
assignment specifies. `sources` is additive: retrieved section headings so an answer
can be traced back to the document.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    session_id: str = Field(min_length=1, max_length=200)
    message: str = Field(min_length=1, max_length=4000)


class Source(BaseModel):
    section: str
    score: float


class ChatResponse(BaseModel):
    session_id: str
    response: str
    sources: list[Source] = Field(default_factory=list)


class ErrorResponse(BaseModel):
    detail: str
