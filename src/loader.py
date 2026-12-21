"""Loads script scenes from JSON and converts them into LlamaIndex Documents."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from llama_index.core import Document

from src.config import SCENES_PATH

REQUIRED_SCENE_FIELDS = {
    "scene_id",
    "episode",
    "scene_number",
    "location",
    "time_of_day",
    "characters",
    "text",
}


def validate_scenes_list(data: Any) -> list[dict[str, Any]]:
    """Validate and normalize a list of scene dictionaries uploaded by a user."""
    if not isinstance(data, list) or len(data) == 0:
        raise ValueError("Script JSON must be a non-empty list of scene objects.")

    cleaned: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    for idx, item in enumerate(data, start=1):
        if not isinstance(item, dict):
            raise ValueError(f"Scene #{idx} must be a JSON object.")

        missing = REQUIRED_SCENE_FIELDS - set(item.keys())
        if missing:
            raise ValueError(
                f"Scene #{idx} is missing required fields: {', '.join(sorted(missing))}"
            )

        sid = str(item["scene_id"]).strip().upper()
        if not sid:
            raise ValueError(f"Scene #{idx} has an empty scene_id.")
        if sid in seen_ids:
            raise ValueError(f"Duplicate scene_id found: {sid}")
        seen_ids.add(sid)

        try:
            episode = int(item["episode"])
            scene_number = int(item["scene_number"])
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Scene {sid}: episode and scene_number must be integers."
            ) from exc

        chars = item["characters"]
        if isinstance(chars, str):
            chars = [c.strip() for c in chars.split(",") if c.strip()]
        elif isinstance(chars, list):
            chars = [str(c).strip() for c in chars if str(c).strip()]
        else:
            raise ValueError(f"Scene {sid}: characters must be a list of names.")
        if not chars:
            chars = ["Unknown"]

        text = str(item["text"]).strip()
        if not text:
            raise ValueError(f"Scene {sid}: text cannot be empty.")

        cleaned.append(
            {
                "scene_id": sid,
                "episode": max(1, episode),
                "scene_number": max(1, scene_number),
                "location": str(item["location"]).strip() or "Unspecified",
                "time_of_day": str(item["time_of_day"]).strip() or "Unspecified",
                "characters": chars,
                "text": text,
            }
        )

    return cleaned


def _split_long_paragraph(text: str, max_words: int = 130) -> list[str]:
    """Split a long bulk paragraph into ~max_words chunks at sentence boundaries."""
    words = text.split()
    if len(words) <= max_words:
        return [text]

    # Split on sentence-ending punctuation followed by whitespace.
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
    if len(sentences) <= 1:
        # Fallback if text has no punctuation: split cleanly by word count.
        return [
            " ".join(words[i : i + max_words])
            for i in range(0, len(words), max_words)
        ]

    chunks: list[str] = []
    current: list[str] = []
    current_words = 0

    for sent in sentences:
        sent_words = len(sent.split())
        if current and current_words + sent_words > max_words:
            chunks.append(" ".join(current))
            current = [sent]
            current_words = sent_words
        else:
            current.append(sent)
            current_words += sent_words

    if current:
        chunks.append(" ".join(current))

    return chunks


def parse_plain_script_to_scenes(raw_text: str, max_words_per_scene: int = 130) -> list[dict[str, Any]]:
    """Convert pasted or uploaded plain-text script/story into scenes automatically.

    1. Splits on headers like 'Scene 1', 'E01_S01', 'Episode 2, Scene 1', 'INT./EXT.'.
    2. Otherwise splits on blank lines between paragraphs.
    3. If any paragraph (or the whole story) is one huge bulk block, automatically
       breaks it into ~130-word scenes at sentence boundaries.
    4. Extracts character names from lines like 'ARJUN: Hello' when present.
    """
    text = raw_text.strip()
    if not text:
        raise ValueError("Please paste or upload some script text first.")

    # Split when a header line starts a new scene (e.g. "Scene 1", "E01_S02", "INT. ...")
    header_pattern = re.compile(
        r"(?im)^(?=(?:scene\s+\d+|e\d{1,2}_s\d{1,2}|episode\s+\d+\s*[,:-]?\s*scene\s+\d+|int\.|ext\.))"
    )
    raw_chunks = [c.strip() for c in header_pattern.split(text) if c.strip()]

    # Fallback: split by blank lines if no scene headers were found.
    if len(raw_chunks) == 1:
        para_chunks = [c.strip() for c in re.split(r"\n\s*\n+", text) if c.strip()]
        if len(para_chunks) > 1:
            raw_chunks = para_chunks

    # Auto-split any oversized bulk paragraph into ~max_words_per_scene chunks.
    chunks: list[str] = []
    for block in raw_chunks:
        chunks.extend(_split_long_paragraph(block, max_words=max_words_per_scene))

    scenes: list[dict[str, Any]] = []
    current_ep = 1

    for i, chunk in enumerate(chunks, start=1):
        # Detect episode & scene numbers if present in the chunk header.
        first_line = chunk.splitlines()[0].strip()
        ep_match = re.search(r"(?i)\bE(\d{1,2})_S(\d{1,2})\b", first_line)
        ep_word = re.search(r"(?i)episode\s+(\d+)", first_line)
        sc_word = re.search(r"(?i)scene\s+(\d+)", first_line)

        if ep_match:
            current_ep = int(ep_match.group(1))
            sc_num = int(ep_match.group(2))
            sid = f"E{current_ep:02d}_S{sc_num:02d}"
        else:
            if ep_word:
                current_ep = int(ep_word.group(1))
            sc_num = int(sc_word.group(1)) if sc_word else i
            sid = f"E{current_ep:02d}_S{sc_num:02d}"

        # Ensure unique scene ID even if repeated headers appear.
        existing = {s["scene_id"] for s in scenes}
        suffix = 1
        base_sid = sid
        while sid in existing:
            sc_num = i + suffix - 1
            sid = f"E{current_ep:02d}_S{sc_num:02d}" if base_sid == sid or suffix > 1 else f"{base_sid}_{suffix}"
            suffix += 1

        # Extract character names from dialogue lines like "RAHUL: ..."
        speakers = re.findall(r"(?m)^\s*([A-Z][A-Za-z ]{1,20})\s*:", chunk)
        chars: list[str] = []
        for sp in speakers:
            name = sp.strip().title()
            if name.lower() not in {"scene", "location", "time", "episode", "characters", "int", "ext", "note"}:
                if name not in chars:
                    chars.append(name)
        if not chars:
            chars = ["Narrator"]

        scenes.append(
            {
                "scene_id": sid,
                "episode": current_ep,
                "scene_number": sc_num,
                "location": first_line[:60] if re.match(r"(?i)(int\.|ext\.)", first_line) else "Unspecified",
                "time_of_day": "Unspecified",
                "characters": chars,
                "text": chunk,
            }
        )

    return scenes


def load_scenes(path: Path = SCENES_PATH) -> list[dict[str, Any]]:
    """Read scenes.json and return the raw list of scene dictionaries."""
    if not path.exists():
        raise FileNotFoundError(f"Scenes file not found: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"Expected a JSON array of scenes in {path}")
    return data


def format_scene_text(scene: dict[str, Any]) -> str:
    """Format a scene dict into rich readable text for embedding and LLM review."""
    characters = ", ".join(scene.get("characters", []))
    return (
        f"Scene {scene['scene_id']} (Episode {scene['episode']}, Scene {scene['scene_number']})\n"
        f"Location: {scene['location']} | Time: {scene['time_of_day']}\n"
        f"Characters: {characters}\n\n"
        f"{scene['text']}"
    )


def scenes_to_documents(scenes: list[dict[str, Any]]) -> list[Document]:
    """Convert raw scene dicts into LlamaIndex Documents (one scene = one Document).

    Each Document carries structured metadata so the retriever can filter by
    character, episode range, or inspect scene IDs directly.
    """
    documents: list[Document] = []
    for scene in scenes:
        characters = list(scene.get("characters", []))
        metadata = {
            "scene_id": str(scene["scene_id"]),
            "episode": int(scene["episode"]),
            "scene_number": int(scene["scene_number"]),
            "location": str(scene["location"]),
            "time_of_day": str(scene["time_of_day"]),
            "characters": characters,
            "characters_csv": ", ".join(characters),
        }
        doc = Document(
            doc_id=str(scene["scene_id"]),
            text=format_scene_text(scene),
            metadata=metadata,
            # Keep raw scene text separate from metadata during embedding tweaks if needed.
            excluded_embed_metadata_keys=["characters_csv"],
            excluded_llm_metadata_keys=["characters_csv"],
        )
        documents.append(doc)
    return documents


def get_all_characters(scenes: list[dict[str, Any]]) -> list[str]:
    """Return a sorted list of unique character names across all scenes."""
    names: set[str] = set()
    for scene in scenes:
        names.update(scene.get("characters", []))
    return sorted(names)


def get_scene_map(scenes: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Build a quick lookup dictionary: scene_id -> scene dict."""
    return {str(s["scene_id"]): s for s in scenes}
