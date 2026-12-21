"""Validates data/scenes.json, data/ground_truth.json, and data/test_queries.json.

Checks:
  - Exactly 60 scenes (10 episodes x 6 scenes)
  - Unique, properly formatted scene IDs (E01_S01 ... E10_S06)
  - Required schema fields present and valid types
  - Word count per scene is within 80-150 words
  - All scene IDs referenced in ground_truth.json and test_queries.json exist
  - Prints a verification table of all 7 planted errors and 2 traps
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent / "data"
REQUIRED_FIELDS = {
    "scene_id",
    "episode",
    "scene_number",
    "location",
    "time_of_day",
    "characters",
    "text",
}


def main() -> int:
    scenes = json.loads((DATA_DIR / "scenes.json").read_text(encoding="utf-8"))
    ground_truth = json.loads((DATA_DIR / "ground_truth.json").read_text(encoding="utf-8"))
    test_queries = json.loads((DATA_DIR / "test_queries.json").read_text(encoding="utf-8"))

    errors: list[str] = []

    if len(scenes) != 60:
        errors.append(f"Expected 60 scenes, found {len(scenes)}")

    expected_ids = {f"E{ep:02d}_S{sc:02d}" for ep in range(1, 11) for sc in range(1, 7)}
    seen_ids: set[str] = set()
    word_counts: list[int] = []

    for i, scene in enumerate(scenes):
        missing = REQUIRED_FIELDS - set(scene.keys())
        if missing:
            errors.append(f"Scene index {i} missing fields: {missing}")
            continue

        sid = scene["scene_id"]
        if sid in seen_ids:
            errors.append(f"Duplicate scene_id: {sid}")
        seen_ids.add(sid)

        if not isinstance(scene["episode"], int) or not (1 <= scene["episode"] <= 10):
            errors.append(f"{sid}: invalid episode {scene['episode']}")
        if not isinstance(scene["scene_number"], int) or not (1 <= scene["scene_number"] <= 6):
            errors.append(f"{sid}: invalid scene_number {scene['scene_number']}")
        if not isinstance(scene["characters"], list) or len(scene["characters"]) == 0:
            errors.append(f"{sid}: characters must be a non-empty list")

        wc = len(scene["text"].split())
        word_counts.append(wc)
        if not (80 <= wc <= 150):
            errors.append(f"{sid}: word count {wc} outside 80-150 range")

    if seen_ids != expected_ids:
        errors.append(f"Missing IDs: {sorted(expected_ids - seen_ids)}")
        errors.append(f"Extra IDs: {sorted(seen_ids - expected_ids)}")

    # Verify ground truth references
    for item in ground_truth["planted_contradictions"] + ground_truth["false_positive_traps"]:
        for sid in item["scenes_involved"]:
            if sid not in seen_ids:
                errors.append(f"ground_truth {item['id']} references unknown scene {sid}")

    # Verify test queries references
    if len(test_queries) != 20:
        errors.append(f"Expected 20 test queries, found {len(test_queries)}")
    for q in test_queries:
        for sid in q["expected_scenes"]:
            if sid not in seen_ids:
                errors.append(f"test_queries {q['id']} references unknown scene {sid}")

    print("=== Dataset Validation Report ===")
    print(f"Scenes count : {len(scenes)}")
    if word_counts:
        print(f"Word counts  : min={min(word_counts)}, max={max(word_counts)}, avg={sum(word_counts)/len(word_counts):.1f}")
    print(f"Queries count: {len(test_queries)} "
          f"(error={sum(q['category']=='error' for q in test_queries)}, "
          f"trap={sum(q['category']=='trap' for q in test_queries)}, "
          f"clean={sum(q['category']=='clean' for q in test_queries)})")

    print("\n=== Planted Contradictions & False-Positive Traps ===")
    print(f"{'ID':<5} {'Type':<21} {'Scenes':<18} Description")
    print("-" * 105)
    for c in ground_truth["planted_contradictions"]:
        print(f"{c['id']:<5} {c['type']:<21} {', '.join(c['scenes_involved']):<18} {c['description']}")
    for t in ground_truth["false_positive_traps"]:
        print(f"{t['id']:<5} {'TRAP (' + t['label'] + ')':<21} {', '.join(t['scenes_involved']):<18} {t['description']}")

    if errors:
        print("\nFAIL — Validation issues found:")
        for e in errors:
            print(f"  - {e}")
        return 1

    print("\nPASS — All dataset validation checks succeeded!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
