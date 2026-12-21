"""Phase 1 smoke test for the Script Continuity Analysis System.

This script verifies the three core building blocks independently:
  (a) Embedding generation works locally with Hugging Face BGE-small.
  (b) Qdrant local persistent insert and vector search work (no Docker needed).
  (c) One Google Gemini 2.5 Flash API call works via LlamaIndex.

Usage (from inside script-continuity/ with venv activated):
  python smoke_test.py

You can also pass --skip-gemini if you haven't added your API key yet.
"""

from __future__ import annotations

import argparse
import shutil
import sys
import traceback
from pathlib import Path

from src.config import (
    EMBEDDING_MODEL,
    GEMINI_MODEL,
    PROJECT_ROOT,
    TEMPERATURE,
    get_gemini_api_key,
)


def test_embedding():
    """(a) Generate one embedding vector locally on CPU."""
    print("\n--- [1/3] Testing local Hugging Face embedding ---")
    print(f"Model: {EMBEDDING_MODEL} (first run downloads ~130 MB and caches it)")

    from llama_index.embeddings.huggingface import HuggingFaceEmbedding

    embed_model = HuggingFaceEmbedding(model_name=EMBEDDING_MODEL)
    sample_text = "Arjun wears his father's silver watch at the police station."
    vector = embed_model.get_text_embedding(sample_text)

    print(f"PASS: Generated embedding with {len(vector)} dimensions.")
    print(f"First 5 values: {[round(v, 4) for v in vector[:5]]}")
    return embed_model


def test_qdrant(embed_model) -> None:
    """(b) Insert sample scenes into local persistent Qdrant and search them."""
    print("\n--- [2/3] Testing local persistent Qdrant ---")
    from llama_index.core import Document, StorageContext, VectorStoreIndex
    from llama_index.vector_stores.qdrant import QdrantVectorStore
    from qdrant_client import QdrantClient

    # Use a temporary folder so we don't pollute the real qdrant_data/ directory.
    smoke_dir: Path = PROJECT_ROOT / "qdrant_smoke_test"
    if smoke_dir.exists():
        shutil.rmtree(smoke_dir)

    client = None
    try:
        client = QdrantClient(path=str(smoke_dir))
        vector_store = QdrantVectorStore(
            client=client,
            collection_name="smoke_test_scenes",
        )
        storage_context = StorageContext.from_defaults(vector_store=vector_store)

        docs = [
            Document(
                text="Raghav's silver watch is placed in the coffin and buried at the cemetery.",
                metadata={"scene_id": "E01_S06", "episode": 1},
            ),
            Document(
                text="Arjun checks the time on his father's silver watch during the morning meeting.",
                metadata={"scene_id": "E07_S02", "episode": 7},
            ),
            Document(
                text="Meera prepares tea in the kitchen while rain taps against the window.",
                metadata={"scene_id": "E02_S01", "episode": 2},
            ),
        ]

        # Build the index and persist embeddings into qdrant_smoke_test/.
        index = VectorStoreIndex.from_documents(
            docs,
            storage_context=storage_context,
            embed_model=embed_model,
        )

        # Retrieve top 2 scenes matching "silver watch".
        retriever = index.as_retriever(similarity_top_k=2)
        results = retriever.retrieve("What happened to the silver watch?")

        print(f"PASS: Stored {len(docs)} documents and retrieved top {len(results)}:")
        for node in results:
            scene_id = node.metadata.get("scene_id")
            score = round(node.score or 0.0, 4)
            print(f"  - {scene_id} (score={score}): {node.get_text()[:65]}...")

        # Verify persistence files exist on disk.
        files = list(smoke_dir.rglob("*"))
        print(f"Disk persistence verified ({len(files)} entries in {smoke_dir.name}/).")
    finally:
        # Close the client cleanly before deleting the temp folder (important on Windows).
        if client is not None:
            client.close()
        if smoke_dir.exists():
            shutil.rmtree(smoke_dir, ignore_errors=True)


def test_gemini() -> bool:
    """(c) Make one minimal call to Google Gemini 2.5 Flash."""
    print("\n--- [3/3] Testing Google Gemini API call ---")
    api_key = get_gemini_api_key()
    if not api_key:
        print("SKIPPED (ACTION NEEDED): GEMINI_API_KEY is not set in .env.")
        print("  1. Copy .env.example to .env")
        print("  2. Paste your free key from https://aistudio.google.com/")
        print("  3. Re-run: python smoke_test.py")
        return False

    from google.genai import types
    from llama_index.llms.google_genai import GoogleGenAI

    print(f"Model: {GEMINI_MODEL}")
    llm = GoogleGenAI(
        model=GEMINI_MODEL,
        api_key=api_key,
        generation_config=types.GenerateContentConfig(
            temperature=TEMPERATURE,
            response_mime_type="application/json",
        ),
    )

    response = llm.complete(
        'Return a JSON object with one key "status" set to "ok" and '
        'one key "message" containing a short greeting.'
    )
    print(f"PASS: Gemini responded with:\n{response.text}")
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 1 smoke test")
    parser.add_argument(
        "--skip-gemini",
        action="store_true",
        help="Run only local embedding and Qdrant tests (no API key needed).",
    )
    args = parser.parse_args()

    print("=== Phase 1 Smoke Test: Script Continuity System ===")
    print(f"Python: {sys.version.split()[0]}")
    print(f"Project root: {PROJECT_ROOT}")

    failed = False

    embed_model = None
    try:
        embed_model = test_embedding()
    except Exception:
        failed = True
        print("FAIL: Embedding test raised an error:")
        traceback.print_exc()

    if embed_model is not None:
        try:
            test_qdrant(embed_model)
        except Exception:
            failed = True
            print("FAIL: Qdrant test raised an error:")
            traceback.print_exc()

    gemini_ok = False
    if args.skip_gemini:
        print("\n--- [3/3] Gemini test skipped (--skip-gemini) ---")
    else:
        try:
            gemini_ok = test_gemini()
        except Exception:
            failed = True
            print("FAIL: Gemini test raised an error:")
            traceback.print_exc()

    print("\n=== Summary ===")
    if failed:
        print("One or more tests FAILED. See full error messages above.")
        return 1
    if not args.skip_gemini and not gemini_ok:
        print("Local tests PASSED. Add GEMINI_API_KEY to .env and re-run to verify Gemini.")
        return 0
    print("All executed tests PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
