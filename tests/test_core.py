"""Unit tests for loader, JSON cleaner, Pydantic validation, and anti-hallucination filter.

Run from script-continuity/:
  pytest -v
"""

from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from src.detector import (
    filter_hallucinated_scene_ids,
    parse_and_validate_report,
    strip_code_fences,
)
from src.loader import (
    get_all_characters,
    get_scene_map,
    load_scenes,
    parse_plain_script_to_scenes,
    scenes_to_documents,
    validate_scenes_list,
)
from src.schemas import Contradiction, Report


# ---------------------------------------------------------------------------
# 1. Loader tests
# ---------------------------------------------------------------------------

def test_load_scenes_returns_60_scenes():
    scenes = load_scenes()
    assert len(scenes) == 60
    ids = [s["scene_id"] for s in scenes]
    assert len(set(ids)) == 60
    assert "E01_S01" in ids
    assert "E10_S06" in ids


def test_scenes_to_documents_metadata():
    scenes = load_scenes()
    docs = scenes_to_documents(scenes)
    assert len(docs) == 60

    first = docs[0]
    assert first.doc_id == "E01_S01"
    for key in ("scene_id", "episode", "scene_number", "location", "time_of_day", "characters"):
        assert key in first.metadata
    assert isinstance(first.metadata["episode"], int)
    assert isinstance(first.metadata["characters"], list)
    assert "Arjun" in first.metadata["characters"]


def test_character_and_scene_map_helpers():
    scenes = load_scenes()
    chars = get_all_characters(scenes)
    for name in ("Arjun", "Meera", "Kamala", "Rohan", "Vikram", "Dev", "Raghav"):
        assert name in chars
    smap = get_scene_map(scenes)
    assert smap["E03_S03"]["episode"] == 3


# ---------------------------------------------------------------------------
# 2. JSON cleaner tests
# ---------------------------------------------------------------------------

def test_strip_code_fences_plain_json():
    raw = '{"contradictions": []}'
    assert strip_code_fences(raw) == '{"contradictions": []}'


def test_strip_code_fences_markdown_json_block():
    raw = 'Here is the output:\n```json\n{"contradictions": []}\n```\nHope this helps!'
    assert strip_code_fences(raw) == '{"contradictions": []}'


def test_strip_code_fences_prose_around_braces():
    raw = 'Analysis complete. {"contradictions": []} End.'
    assert strip_code_fences(raw) == '{"contradictions": []}'


def test_parse_and_validate_report_valid():
    raw = """```json
    {
      "contradictions": [
        {
          "type": "object",
          "severity": "high",
          "scenes_involved": ["e01_s06", "E07_S02"],
          "explanation": "Watch was buried then worn.",
          "evidence": ["Buried in E01_S06", "Worn in E07_S02"],
          "suggested_fix": "Replace with a different watch in E07_S02.",
          "confidence": 0.92
        }
      ]
    }
    ```"""
    report = parse_and_validate_report(raw)
    assert len(report.contradictions) == 1
    assert report.contradictions[0].scenes_involved == ["E01_S06", "E07_S02"]


def test_parse_and_validate_report_bad_json_raises():
    with pytest.raises(json.JSONDecodeError):
        parse_and_validate_report("{not valid json")


# ---------------------------------------------------------------------------
# 3. Pydantic validation tests
# ---------------------------------------------------------------------------

def test_pydantic_rejects_invalid_type():
    with pytest.raises(ValidationError):
        Contradiction(
            type="plot_hole",  # invalid literal
            severity="high",
            scenes_involved=["E01_S01"],
            explanation="Test",
            evidence=["Quote"],
            suggested_fix="Fix",
            confidence=0.5,
        )


def test_pydantic_rejects_confidence_out_of_range():
    with pytest.raises(ValidationError):
        Contradiction(
            type="dialogue",
            severity="medium",
            scenes_involved=["E02_S04", "E05_S03"],
            explanation="Test",
            evidence=["Quote"],
            suggested_fix="Fix",
            confidence=1.5,  # must be 0..1
        )


def test_pydantic_rejects_empty_scenes():
    with pytest.raises(ValidationError):
        Contradiction(
            type="timeline",
            severity="low",
            scenes_involved=[],
            explanation="Test",
            evidence=["Quote"],
            suggested_fix="Fix",
            confidence=0.3,
        )


# ---------------------------------------------------------------------------
# 4. Anti-hallucination scene-ID check tests
# ---------------------------------------------------------------------------

def test_filter_hallucinated_scene_ids_removes_invalid_only():
    report = Report(
        contradictions=[
            Contradiction(
                type="object",
                severity="high",
                scenes_involved=["E08_S05", "E09_S01", "E99_S99"],
                explanation="Car destroyed then driven.",
                evidence=["Burned", "Driven"],
                suggested_fix="Use a taxi in E09_S01.",
                confidence=0.95,
            )
        ]
    )
    cleaned, removed = filter_hallucinated_scene_ids(report, {"E08_S05", "E09_S01"})
    assert removed == ["E99_S99"]
    assert len(cleaned.contradictions) == 1
    assert cleaned.contradictions[0].scenes_involved == ["E08_S05", "E09_S01"]


def test_filter_hallucinated_scene_ids_drops_fully_hallucinated_finding():
    report = Report(
        contradictions=[
            Contradiction(
                type="other",
                severity="low",
                scenes_involved=["E11_S01", "E12_S02"],
                explanation="Made up scenes.",
                evidence=["Fake quote"],
                suggested_fix="Remove.",
                confidence=0.2,
            )
        ]
    )
    cleaned, removed = filter_hallucinated_scene_ids(report, {"E01_S01", "E01_S02"})
    assert set(removed) == {"E11_S01", "E12_S02"}
    assert cleaned.contradictions == []


# ---------------------------------------------------------------------------
# 5. Custom script upload & plain-text parser tests
# ---------------------------------------------------------------------------

def test_validate_scenes_list_accepts_valid_custom_script():
    custom = [
        {
            "scene_id": "e01_s01",
            "episode": 1,
            "scene_number": 1,
            "location": "Cafe",
            "time_of_day": "Morning",
            "characters": "Ravi, Sita",
            "text": "RAVI: Hello! SITA: Hi!",
        }
    ]
    cleaned = validate_scenes_list(custom)
    assert len(cleaned) == 1
    assert cleaned[0]["scene_id"] == "E01_S01"
    assert cleaned[0]["characters"] == ["Ravi", "Sita"]


def test_validate_scenes_list_rejects_missing_fields():
    with pytest.raises(ValueError, match="missing required fields"):
        validate_scenes_list([{"scene_id": "E01_S01", "text": "Incomplete scene"}])


def test_parse_plain_script_to_scenes_splits_and_extracts_characters():
    raw = """Scene 1
RAVI: I lost my red wallet yesterday.
SITA: Don't worry, we will look for it.

Scene 2
RAVI: Let me pay for coffee with my red wallet.
SITA: Wait, didn't you lose it?"""
    parsed = parse_plain_script_to_scenes(raw)
    assert len(parsed) == 2
    assert parsed[0]["scene_id"] == "E01_S01"
    assert parsed[1]["scene_id"] == "E01_S02"
    assert "Ravi" in parsed[0]["characters"]
    assert "Sita" in parsed[0]["characters"]


def test_parse_bulk_single_paragraph_auto_chunks_at_sentences():
    # Build one giant ~300-word paragraph with NO newlines or scene headers.
    sentence = "Arjun walked down the quiet rainy street carrying a heavy brass lantern past the locked gate. "
    bulk_story = (sentence * 20).strip()
    parsed = parse_plain_script_to_scenes(bulk_story, max_words_per_scene=100)
    assert len(parsed) >= 3
    assert parsed[0]["scene_id"] == "E01_S01"
    assert parsed[1]["scene_id"] == "E01_S02"
    for sc in parsed:
        assert len(sc["text"].split()) <= 105
