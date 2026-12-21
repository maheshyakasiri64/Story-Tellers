"""Scene retrieval with top-K search, metadata filters, per-character mode, and optional reranker."""

from __future__ import annotations

import re
from typing import Any

from llama_index.core import VectorStoreIndex
from llama_index.core.schema import NodeWithScore

from src.config import RERANKER_FETCH_K, RERANKER_MODEL, TOP_K, USE_RERANKER

# Lazy-loaded cross-encoder reranker (only downloaded/loaded when toggled ON).
_RERANKER: Any = None


def _get_reranker(top_n: int) -> Any:
    """Return a cached SentenceTransformerRerank instance."""
    global _RERANKER
    from llama_index.core.postprocessor import SentenceTransformerRerank

    if _RERANKER is None:
        _RERANKER = SentenceTransformerRerank(
            model=RERANKER_MODEL,
            top_n=top_n,
        )
    else:
        _RERANKER.top_n = top_n
    return _RERANKER


def detect_characters_in_query(query: str, known_characters: list[str]) -> list[str]:
    """Find character names mentioned in the user's natural-language query."""
    matched: list[str] = []
    for name in known_characters:
        if re.search(rf"\b{re.escape(name)}\b", query, flags=re.IGNORECASE):
            matched.append(name)
    return matched


def _matches_filters(
    node: NodeWithScore,
    character_filter: str | list[str] | None,
    episode_range: tuple[int, int] | None,
) -> bool:
    """Check whether a retrieved node satisfies character and episode-range filters."""
    meta = node.node.metadata or {}

    if episode_range is not None:
        ep = int(meta.get("episode", 0))
        if not (episode_range[0] <= ep <= episode_range[1]):
            return False

    if character_filter:
        wanted = (
            [character_filter]
            if isinstance(character_filter, str)
            else list(character_filter)
        )
        wanted_lower = {w.lower() for w in wanted if w and w.lower() != "all"}
        if wanted_lower:
            scene_chars = {c.lower() for c in meta.get("characters", [])}
            if not (scene_chars & wanted_lower):
                return False

    return True


def _sort_chronologically(nodes: list[NodeWithScore]) -> list[NodeWithScore]:
    """Sort scenes by episode then scene_number so the LLM reads the timeline clearly."""
    return sorted(
        nodes,
        key=lambda n: (
            int((n.node.metadata or {}).get("episode", 0)),
            int((n.node.metadata or {}).get("scene_number", 0)),
        ),
    )


def retrieve_scenes(
    query: str,
    index: VectorStoreIndex,
    top_k: int = TOP_K,
    character_filter: str | list[str] | None = None,
    episode_range: tuple[int, int] | None = None,
    use_reranker: bool = USE_RERANKER,
    per_character_mode: bool = False,
    known_characters: list[str] | None = None,
    per_character_extra: int = 3,
    chronological: bool = False,
) -> list[NodeWithScore]:
    """Retrieve the most relevant scenes for a query.

    Notes for beginners:
    - Because our corpus is 60 scenes, fetching a wider candidate pool first and
      applying exact metadata filtering in Python avoids local-Qdrant list-filter
      quirks while keeping results fast (<100 ms).
    - When per_character_mode=True and the query names a character (e.g. "Kamala"),
      we also fetch top scenes specifically about that character so scattered clues
      across episodes aren't missed.
    - When use_reranker=True, the cross-encoder reranks candidates before trimming
      to top_k.
    """
    has_filters = bool(
        (character_filter and character_filter != "All") or episode_range is not None
    )

    # Fetch extra candidates when filtering or reranking so we still fill top_k.
    if has_filters:
        fetch_k = 60
    elif use_reranker:
        fetch_k = max(RERANKER_FETCH_K, top_k * 2)
    else:
        fetch_k = top_k

    retriever = index.as_retriever(similarity_top_k=fetch_k)
    candidates = retriever.retrieve(query)

    # Apply metadata filters
    filtered = [
        n for n in candidates if _matches_filters(n, character_filter, episode_range)
    ]

    # Optional reranker pass
    if use_reranker and filtered:
        reranker = _get_reranker(top_n=top_k)
        results = reranker.postprocess_nodes(filtered, query_str=query)
    else:
        results = filtered[:top_k]

    # Optional per-character boost: merge extra scenes featuring mentioned characters.
    if per_character_mode and known_characters:
        mentioned = detect_characters_in_query(query, known_characters)
        seen_ids = {str((n.node.metadata or {}).get("scene_id")) for n in results}
        if mentioned:
            wide_pool = (
                filtered if has_filters else index.as_retriever(similarity_top_k=60).retrieve(query)
            )
            for char_name in mentioned:
                added = 0
                for node in wide_pool:
                    sid = str((node.node.metadata or {}).get("scene_id"))
                    chars = {c.lower() for c in (node.node.metadata or {}).get("characters", [])}
                    if char_name.lower() in chars and sid not in seen_ids:
                        if _matches_filters(node, character_filter, episode_range):
                            results.append(node)
                            seen_ids.add(sid)
                            added += 1
                            if added >= per_character_extra:
                                break

    # Deduplicate safely (preserving order / highest score)
    deduped: list[NodeWithScore] = []
    seen: set[str] = set()
    for node in results:
        sid = str((node.node.metadata or {}).get("scene_id"))
        if sid not in seen:
            seen.add(sid)
            deduped.append(node)

    if chronological:
        return _sort_chronologically(deduped)
    return deduped
