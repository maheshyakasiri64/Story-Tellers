"""Central configuration for the Script Continuity Analysis System.

All model names, file paths, retrieval settings, and feature toggles live here
so you can change them in one place without hunting through multiple files.
"""

from pathlib import Path
import os

from dotenv import load_dotenv

# Resolve project root as the folder containing src/, data/, app.py, etc.
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

# Load variables from .env (if the file exists) into os.environ.
# override=False means existing environment variables take priority.
load_dotenv(dotenv_path=PROJECT_ROOT / ".env", override=False)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
DATA_DIR: Path = PROJECT_ROOT / "data"
SCENES_PATH: Path = DATA_DIR / "scenes.json"
GROUND_TRUTH_PATH: Path = DATA_DIR / "ground_truth.json"
TEST_QUERIES_PATH: Path = DATA_DIR / "test_queries.json"

QDRANT_PATH: Path = PROJECT_ROOT / "qdrant_data"
QDRANT_COLLECTION: str = "the_last_letter_scenes"

RESULTS_DIR: Path = PROJECT_ROOT / "results"
CACHE_PATH: Path = RESULTS_DIR / "query_cache.json"

# ---------------------------------------------------------------------------
# Model Names (pretrained only — no training or fine-tuning required)
# ---------------------------------------------------------------------------
# Note: Google retired gemini-2.5-flash for new API keys (returns 404 NOT_FOUND)
# and recommends gemini-3.5-flash-lite instead. Change this one line anytime.
GEMINI_MODEL: str = "gemini-3.5-flash-lite"
EMBEDDING_MODEL: str = "BAAI/bge-small-en-v1.5"
RERANKER_MODEL: str = "BAAI/bge-reranker-base"

# ---------------------------------------------------------------------------
# Retrieval & LLM Settings
# ---------------------------------------------------------------------------
TOP_K: int = 8              # Default number of scenes to retrieve (range: 4-15)
TOP_K_MIN: int = 4
TOP_K_MAX: int = 15

USE_RERANKER: bool = False  # Toggle for optional BGE cross-encoder reranker
RERANKER_TOP_N: int = 8     # How many scenes remain after reranking
RERANKER_FETCH_K: int = 16  # Fetch extra candidates before reranking

TEMPERATURE: float = 0.1    # Low temperature for consistent, factual JSON output
MAX_RETRIES: int = 3        # Retry attempts for transient API/rate-limit errors


def get_gemini_api_key() -> str | None:
    """Return the Gemini API key from environment/.env, or None if missing/placeholder."""
    key = os.getenv("GEMINI_API_KEY", "").strip()
    if not key or key == "your_key_here":
        return None
    return key
