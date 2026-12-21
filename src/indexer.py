"""Builds, persists, loads, and rebuilds the local Qdrant vector index.

Local embedded Qdrant stores vectors directly in qdrant_data/ — no Docker needed.
We cache the QdrantClient instance in this module so repeated queries don't hit
Windows file-lock errors ("Storage folder is already accessed by another instance").
"""

from __future__ import annotations

import atexit
import gc
import shutil
import sys
import threading
from pathlib import Path
from typing import TYPE_CHECKING, Any

from src.config import EMBEDDING_MODEL, QDRANT_COLLECTION, QDRANT_PATH, SCENES_PATH
from src.loader import load_scenes, scenes_to_documents

if TYPE_CHECKING:
    from llama_index.core import VectorStoreIndex
    from llama_index.embeddings.huggingface import HuggingFaceEmbedding
    from qdrant_client import QdrantClient

# Process-wide cache attached to sys so Streamlit module reloads never lose open Qdrant handles.
if not hasattr(sys, "_SC_INDEXER_STATE"):
    sys._SC_INDEXER_STATE = {
        "lock": threading.RLock(),
        "embed_model": None,
        "qdrant_client": None,
        "qdrant_path": None,
    }


def _state() -> dict[str, Any]:
    return sys._SC_INDEXER_STATE


def get_embed_model(model_name: str = EMBEDDING_MODEL) -> HuggingFaceEmbedding:
    """Load (and cache) the local Hugging Face embedding model on CPU."""
    st_cache = _state()
    with st_cache["lock"]:
        if st_cache["embed_model"] is None or st_cache["embed_model"].model_name != model_name:
            from llama_index.embeddings.huggingface import HuggingFaceEmbedding

            st_cache["embed_model"] = HuggingFaceEmbedding(model_name=model_name)
        return st_cache["embed_model"]


def close_client() -> None:
    """Safely close the cached Qdrant client to release the local disk lock."""
    st_cache = _state()
    with st_cache["lock"]:
        client = st_cache.get("qdrant_client")
        if client is not None:
            try:
                client.close()
            except Exception:
                pass
            st_cache["qdrant_client"] = None
            st_cache["qdrant_path"] = None
        gc.collect()


# Ensure clean shutdown when the Python process exits.
atexit.register(close_client)


def get_qdrant_client(path: Path = QDRANT_PATH) -> QdrantClient:
    """Return a cached local QdrantClient for the given directory."""
    st_cache = _state()
    with st_cache["lock"]:
        resolved = path.resolve()
        if st_cache["qdrant_client"] is not None and st_cache["qdrant_path"] == resolved:
            return st_cache["qdrant_client"]
        close_client()
        resolved.mkdir(parents=True, exist_ok=True)
        from qdrant_client import QdrantClient

        try:
            client = QdrantClient(path=str(resolved))
        except RuntimeError:
            # Force garbage collection of any unclosed handle from a Streamlit reload and retry once.
            gc.collect()
            client = QdrantClient(path=str(resolved))
        st_cache["qdrant_client"] = client
        st_cache["qdrant_path"] = resolved
        return client


def get_index_status(
    qdrant_path: Path = QDRANT_PATH,
    collection_name: str = QDRANT_COLLECTION,
) -> dict[str, Any]:
    """Inspect whether the persistent Qdrant index exists and how many scenes it holds."""
    if not qdrant_path.exists():
        return {
            "exists": False,
            "count": 0,
            "collection": collection_name,
            "path": str(qdrant_path),
        }
    try:
        client = get_qdrant_client(qdrant_path)
        collections = {c.name for c in client.get_collections().collections}
        if collection_name not in collections:
            return {
                "exists": False,
                "count": 0,
                "collection": collection_name,
                "path": str(qdrant_path),
            }
        info = client.get_collection(collection_name)
        count = int(info.points_count or 0)
        return {
            "exists": count > 0,
            "count": count,
            "collection": collection_name,
            "path": str(qdrant_path),
        }
    except Exception as exc:
        return {
            "exists": False,
            "count": 0,
            "collection": collection_name,
            "path": str(qdrant_path),
            "error": str(exc),
        }


def build_index(
    scenes_path: Path = SCENES_PATH,
    qdrant_path: Path = QDRANT_PATH,
    collection_name: str = QDRANT_COLLECTION,
    rebuild: bool = False,
) -> VectorStoreIndex:
    """Build or load the persistent Qdrant index (one scene = one vector).

    If the collection already exists with vectors and rebuild=False, it loads
    straight from disk without re-embedding any scenes.
    """
    from llama_index.core import StorageContext, VectorStoreIndex
    from llama_index.vector_stores.qdrant import QdrantVectorStore

    embed_model = get_embed_model()

    if rebuild:
        close_client()
        if qdrant_path.exists():
            shutil.rmtree(qdrant_path, ignore_errors=True)

    status = get_index_status(qdrant_path, collection_name)
    client = get_qdrant_client(qdrant_path)
    vector_store = QdrantVectorStore(client=client, collection_name=collection_name)

    if status["exists"] and not rebuild:
        return VectorStoreIndex.from_vector_store(
            vector_store=vector_store,
            embed_model=embed_model,
        )

    # Fresh build: convert all scenes to LlamaIndex Documents and embed them.
    scenes = load_scenes(scenes_path)
    documents = scenes_to_documents(scenes)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    index = VectorStoreIndex.from_documents(
        documents,
        storage_context=storage_context,
        embed_model=embed_model,
        show_progress=False,
    )
    return index
