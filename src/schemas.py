"""Pydantic schemas validating structured JSON output from Gemini."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator


ContradictionType = Literal[
    "character_knowledge",
    "object",
    "dialogue",
    "timeline",
    "other",
]

SeverityLevel = Literal["high", "medium", "low"]


class Contradiction(BaseModel):
    """A single narrative contradiction found across retrieved script scenes."""

    type: ContradictionType = Field(
        description="Category of contradiction."
    )
    severity: SeverityLevel = Field(
        description="Story impact level: high, medium, or low."
    )
    scenes_involved: list[str] = Field(
        min_length=1,
        description="List of exact scene IDs involved (e.g. ['E01_S06', 'E07_S02']).",
    )
    explanation: str = Field(
        min_length=1,
        description="Clear, concise explanation of why these scenes contradict each other.",
    )
    evidence: list[str] = Field(
        min_length=1,
        description="Short quotes or accurate paraphrases from the cited scenes.",
    )
    suggested_fix: str = Field(
        min_length=1,
        description="Practical script rewrite suggestion to fix the contradiction.",
    )
    confidence: float = Field(
        ge=0.0,
        le=1.0,
        description="Confidence score between 0.0 and 1.0.",
    )

    @field_validator("scenes_involved")
    @classmethod
    def clean_scene_ids(cls, value: list[str]) -> list[str]:
        cleaned = [str(s).strip().upper() for s in value if str(s).strip()]
        if not cleaned:
            raise ValueError("scenes_involved must contain at least one scene ID")
        return cleaned


class Report(BaseModel):
    """Top-level report returned for every continuity analysis query."""

    contradictions: list[Contradiction] = Field(default_factory=list)
