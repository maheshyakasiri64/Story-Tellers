"""Evaluation harness for the Script Continuity Analysis System.

Runs all 20 queries in data/test_queries.json against data/ground_truth.json
and reports:
  - Retrieval hit rate (all expected conflicting scenes retrieved)
  - Recall (unique planted contradictions detected / 7)
  - Precision (real contradiction flags / total flags across all queries)
  - Trap false-positive count (Trap A and Trap B)
  - JSON validity rate without retry
  - Average latency per query

Results are saved to results/eval_results.csv (plus results/eval_summary_<tag>.json).

Example usage:
  python -m src.evaluate --top-k 8 --tag baseline
  python -m src.evaluate --top-k 12 --per-character --tag improved_k12_perchar
  python -m src.evaluate --top-k 8 --reranker --tag reranker_on
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import (
    GROUND_TRUTH_PATH,
    RESULTS_DIR,
    TEST_QUERIES_PATH,
    TOP_K,
    USE_RERANKER,
)
from src.detector import detect_contradictions
from src.indexer import build_index
from src.loader import get_all_characters, load_scenes
from src.retriever import retrieve_scenes


def _is_match_for_contradiction(
    predicted_scenes: set[str],
    gt_scenes: set[str],
) -> bool:
    """True when a finding cites ALL scenes of a ground-truth contradiction pair."""
    return gt_scenes.issubset(predicted_scenes)


def _find_matching_gt_id(
    predicted_scenes: list[str],
    planted: list[dict[str, Any]],
) -> str | None:
    pred_set = {s.upper() for s in predicted_scenes}
    for item in planted:
        gt_set = {s.upper() for s in item["scenes_involved"]}
        if _is_match_for_contradiction(pred_set, gt_set):
            return item["id"]
    return None


def run_evaluation(
    top_k: int = TOP_K,
    per_character: bool = False,
    use_reranker: bool = USE_RERANKER,
    tag: str = "baseline",
    use_cache: bool = True,
    delay_seconds: float = 0.0,
) -> dict[str, Any]:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    scenes = load_scenes()
    known_chars = get_all_characters(scenes)
    ground_truth = json.loads(GROUND_TRUTH_PATH.read_text(encoding="utf-8"))
    queries = json.loads(TEST_QUERIES_PATH.read_text(encoding="utf-8"))

    planted = ground_truth["planted_contradictions"]
    traps = ground_truth["false_positive_traps"]
    trap_scene_map = {t["id"]: {s.upper() for s in t["scenes_involved"]} for t in traps}

    print(
        f"\n=== Running Evaluation [{tag}] | top_k={top_k} | "
        f"per_character={per_character} | reranker={use_reranker} ==="
    )

    index = build_index(rebuild=False)

    rows: list[dict[str, Any]] = []
    found_error_ids: set[str] = set()
    trap_fp_ids: set[str] = set()
    total_flags = 0
    real_flags = 0
    error_queries_count = 0
    error_queries_hit = 0
    valid_first_try_count = 0
    latencies: list[float] = []

    for q in queries:
        t0 = time.perf_counter()
        nodes = retrieve_scenes(
            query=q["query"],
            index=index,
            top_k=top_k,
            use_reranker=use_reranker,
            per_character_mode=per_character,
            known_characters=known_chars,
        )
        retrieved_ids = [str((n.node.metadata or {}).get("scene_id", "")).upper() for n in nodes]
        retrieved_set = set(retrieved_ids)

        expected = [s.upper() for s in q["expected_scenes"]]
        retrieval_hit = set(expected).issubset(retrieved_set)

        if q["category"] == "error":
            error_queries_count += 1
            if retrieval_hit:
                error_queries_hit += 1

        det = detect_contradictions(
            query=q["query"],
            nodes=nodes,
            use_cache=use_cache,
        )
        total_latency = time.perf_counter() - t0
        latencies.append(det.latency_seconds if not det.from_cache else total_latency)

        if det.json_valid_first_try:
            valid_first_try_count += 1

        contradictions = det.report.contradictions
        matched_ids: list[str] = []
        q_trap_fps: list[str] = []
        q_real = 0

        for item in contradictions:
            total_flags += 1
            match_id = _find_matching_gt_id(item.scenes_involved, planted)
            if match_id:
                q_real += 1
                real_flags += 1
                found_error_ids.add(match_id)
                matched_ids.append(match_id)
            else:
                pred_set = {s.upper() for s in item.scenes_involved}
                for tid, tscenes in trap_scene_map.items():
                    if pred_set & tscenes:
                        trap_fp_ids.add(tid)
                        q_trap_fps.append(tid)

        rows.append(
            {
                "tag": tag,
                "query_id": q["id"],
                "category": q["category"],
                "target_id": q["target_id"] or "",
                "expected_scenes": ", ".join(expected),
                "retrieved_scenes": ", ".join(retrieved_ids),
                "retrieval_hit": retrieval_hit,
                "num_flags": len(contradictions),
                "real_flags": q_real,
                "matched_gt_ids": ", ".join(sorted(set(matched_ids))),
                "trap_fps": ", ".join(sorted(set(q_trap_fps))),
                "json_valid_first_try": det.json_valid_first_try,
                "retried": det.retried,
                "from_cache": det.from_cache,
                "latency_s": round(det.latency_seconds, 3),
                "error": det.error or "",
            }
        )

        print(
            f"  {q['id']} [{q['category']:<5}] hit={str(retrieval_hit):<5} "
            f"flags={len(contradictions)} matched={matched_ids or '-'} "
            f"trap_fp={q_trap_fps or '-'} valid1={det.json_valid_first_try} "
            f"({det.latency_seconds:.2f}s)"
        )

        if delay_seconds > 0 and not det.from_cache:
            time.sleep(delay_seconds)

    df = pd.DataFrame(rows)
    csv_path = RESULTS_DIR / "eval_results.csv"
    df.to_csv(csv_path, index=False, encoding="utf-8")

    # Also save per-run CSV so before/after runs aren't overwritten.
    df.to_csv(RESULTS_DIR / f"eval_{tag}.csv", index=False, encoding="utf-8")

    retrieval_hit_rate = (
        error_queries_hit / error_queries_count if error_queries_count else 0.0
    )
    recall = len(found_error_ids) / len(planted) if planted else 0.0
    precision = real_flags / total_flags if total_flags else 1.0
    json_validity_rate = valid_first_try_count / len(queries) if queries else 0.0
    avg_latency = sum(latencies) / len(latencies) if latencies else 0.0

    summary = {
        "tag": tag,
        "top_k": top_k,
        "per_character": per_character,
        "use_reranker": use_reranker,
        "retrieval_hit_rate": round(retrieval_hit_rate, 3),
        "error_queries_hit": f"{error_queries_hit}/{error_queries_count}",
        "recall": round(recall, 3),
        "planted_found": f"{len(found_error_ids)}/{len(planted)}",
        "found_ids": sorted(found_error_ids),
        "missed_ids": sorted({c["id"] for c in planted} - found_error_ids),
        "precision": round(precision, 3),
        "real_vs_total_flags": f"{real_flags}/{total_flags}",
        "trap_false_positives": len(trap_fp_ids),
        "trap_fp_ids": sorted(trap_fp_ids),
        "json_validity_rate": round(json_validity_rate, 3),
        "avg_latency_s": round(avg_latency, 3),
    }

    summary_path = RESULTS_DIR / f"eval_summary_{tag}.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n--- Summary Metrics ---")
    print(f"Retrieval Hit Rate (error queries) : {retrieval_hit_rate:.1%} ({error_queries_hit}/{error_queries_count})")
    print(f"Recall (planted errors found)      : {recall:.1%} ({len(found_error_ids)}/{len(planted)})  missed={summary['missed_ids']}")
    print(f"Precision (real flags / all flags) : {precision:.1%} ({real_flags}/{total_flags})")
    print(f"Trap False Positives (A / B)       : {len(trap_fp_ids)}/2  {sorted(trap_fp_ids)}")
    print(f"JSON Validity Rate (1st try)       : {json_validity_rate:.1%} ({valid_first_try_count}/{len(queries)})")
    print(f"Average Latency / Query            : {avg_latency:.2f}s")
    print(f"Saved CSV                          : {csv_path}")

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate script continuity RAG pipeline")
    parser.add_argument("--top-k", type=int, default=TOP_K)
    parser.add_argument("--per-character", action="store_true")
    parser.add_argument("--reranker", action="store_true")
    parser.add_argument("--tag", type=str, default="baseline")
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--delay", type=float, default=0.5, help="Seconds between live API calls")
    args = parser.parse_args()

    run_evaluation(
        top_k=args.top_k,
        per_character=args.per_character,
        use_reranker=args.reranker,
        tag=args.tag,
        use_cache=not args.no_cache,
        delay_seconds=args.delay,
    )


if __name__ == "__main__":
    main()
