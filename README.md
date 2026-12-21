# AI-Powered Script Continuity and Narrative Consistency Analysis System

A beginner-friendly **Retrieval-Augmented Generation (RAG)** project that analyzes a multi-episode TV script (*"The Last Letter"*, 10 episodes × 6 scenes = 60 scenes) and reports narrative contradictions as **validated structured JSON**.

Built with **LlamaIndex**, **local persistent Qdrant** (no Docker), **Hugging Face local CPU embeddings** (`BAAI/bge-small-en-v1.5`), **Google Gemini** (`gemini-3.5-flash-lite` via `llama-index-llms-google-genai`), **Pydantic**, and **Streamlit**.

---

## Architecture

```text
                       +----------------------------+
                       |   data/scenes.json (60)    |
                       +-------------+--------------+
                                     |
                               src/loader.py
                         (Documents + Metadata)
                                     |
                          BAAI/bge-small-en-v1.5
                            (local CPU, 384-d)
                                     |
                               src/indexer.py
                       +-------------v--------------+
                       |  Qdrant Local Persistent   |
                       |      (./qdrant_data)       |
                       +-------------+--------------+
                                     |
  User Question                      | top-K search + filters
  (Streamlit UI / CLI)               | + per-character boost
          |                          | + optional BGE reranker
          +----------------> src/retriever.py
                                     |
                       Chronologically ordered scenes
                                     |
                               src/prompts.py
                     (rules, trap guards, JSON schema)
                                     |
                               src/detector.py
                       +-------------v--------------+
                       | Google Gemini API (JSON)   |
                       | temp=0.1, retry x1 on err  |
                       +-------------+--------------+
                                     |
                      Strip fences + Pydantic Report
                    + Scene-ID anti-hallucination check
                         + Disk cache (query_cache)
                                     |
                       +-------------v--------------+
                       |  app.py (Streamlit Cards)  |
                       |  & results/eval_results.csv|
                       +----------------------------+
```

---

## Project Structure

```text
script-continuity/
├── data/
│   ├── scenes.json          # 60 synthetic TV scenes ("The Last Letter")
│   ├── ground_truth.json    # 7 planted contradictions + 2 false-positive traps
│   └── test_queries.json    # 20 evaluation queries (12 error, 2 trap, 6 clean)
├── src/
│   ├── config.py            # All model names, paths, TOP_K, toggles, temperature
│   ├── loader.py            # JSON -> LlamaIndex Documents with metadata
│   ├── indexer.py           # Local persistent Qdrant build / load / rebuild
│   ├── retriever.py         # Top-K, filters, per-character mode, optional reranker
│   ├── prompts.py           # System/user/retry prompts (anti-trap rules)
│   ├── schemas.py           # Pydantic Contradiction & Report models
│   ├── detector.py          # Gemini call, JSON cleaning, retry, cache, ID check
│   └── evaluate.py          # Benchmarks all 20 queries -> results/eval_results.csv
├── tests/
│   └── test_core.py         # pytest unit tests (13 tests)
├── results/                 # Evaluation CSVs, summaries, query cache
├── app.py                   # Streamlit web UI
├── generate_dataset.py      # Reproduces data/*.json
├── validate_dataset.py      # Validates schema, counts, word ranges, truth table
├── smoke_test.py            # Verifies embeddings, Qdrant, and Gemini
├── pytest.ini               # Configures pytest testpaths and pythonpath
├── requirements.txt         # Pinned working versions
├── .env.example             # Template for GEMINI_API_KEY
└── .gitignore
```

---

## Quick Setup (Windows PowerShell)

```powershell
cd script-continuity
python -m venv venv
.\venv\Scripts\Activate.ps1

# Optional: install CPU-only PyTorch first to save ~2 GB
pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

# Add your free Google AI Studio key
Copy-Item .env.example .env
# Edit .env -> set GEMINI_API_KEY=your_actual_key
```

> **Note on Gemini model ID:** Google retired `gemini-2.5-flash` for new API keys (returning `404 NOT_FOUND`) and recommends `gemini-3.5-flash-lite`. The model ID lives in a single place (`GEMINI_MODEL` in `src/config.py`), so you can change it anytime.

---

## Running Each Step

1. **Smoke test (embeddings + Qdrant + Gemini):**
   ```powershell
   python smoke_test.py
   ```
2. **Validate the dataset:**
   ```powershell
   python validate_dataset.py
   ```
3. **Launch the Streamlit UI:**
   ```powershell
   streamlit run app.py
   ```
   *(Click **Build / Rebuild Index** in the sidebar on first run if `qdrant_data/` does not exist yet.)*
4. **Run the evaluation benchmark:**
   ```powershell
   python -m src.evaluate --top-k 8 --tag baseline
   python -m src.evaluate --top-k 15 --per-character --tag k15_perchar
   python -m src.evaluate --top-k 12 --per-character --tag prompt_v2_k12_perchar
   # Optional reranker (~1.1 GB download on first use):
   python -m src.evaluate --top-k 8 --reranker --tag reranker_on
   ```
5. **Run unit tests:**
   ```powershell
   pytest -v
   ```

---

## Evaluation Results (Measured on `gemini-3.5-flash-lite`)

| Run | Configuration | Retrieval Hit (Error Queries) | Recall (Planted Errors) | Precision (Real / Total Flags) | Trap False Positives | JSON Valid (1st Try) | Avg Latency |
|---|---|---:|---:|---:|---:|---:|---:|
| **Baseline** | `top_k=8`, `per_char=False`, `prompt v1` | 66.7% (8/12) | 71.4% (5/7) | 88.9% (8/9) | 1/2 (`T2`) | **100.0%** (20/20) | 1.89s |
| **Exp 2** | `top_k=15`, `per_char=True`, `prompt v1` | **75.0%** (9/12) | 71.4% (5/7) | 84.6% (11/13) | **0/2** | **100.0%** (20/20) | 2.49s |
| **Exp 3** | `top_k=12`, `per_char=True`, `prompt v2` | 66.7% (8/12) | 71.4% (5/7) | **90.0%** (9/10) | 1/2 (`T2`) | **100.0%** (20/20) | 2.45s |

### Key Findings
- Whenever **both** conflicting scenes were retrieved (`C2` watch, `C3` car, `C4` Rohan/Pune, `C5` Vikram/Dev, `C6` blind Kamala), Gemini caught **5/5 (100%)** with valid JSON on the very first try and **zero** hallucinated scene IDs.
- **Why `C1` and `C7` were missed (classic dense-RAG lesson):**
  - `Q01` (`C1`): `E06_S03` ranked **#2/60**, while `E04_S05` ranked **#40/60** (`score=0.6332`) because `"Dad's letter"` appears in only one short sentence inside a scene mostly about revenue dates.
  - `Q12` (`C7`): `E09_S02` ranked **#24/60** and `E01_S01` ranked **#41/60** because both scenes say *"Dad died"* rather than *"Raghav Rao died"* — a wording/entity mismatch for dense embeddings.
- **Trap handling:** `Q13` (Dev's deliberate lie) and `Q14` (direct flashback question) scored **0 false positives** in all three runs. With `top_k=15` + per-character mode, even indirect trap false positives dropped to **0/2**.

---

## Key Implementation Notes & Limitations

- **LlamaIndex + Google GenAI quirk:** In `llama-index-llms-google-genai==0.12.1`, passing `system_prompt=` to `GoogleGenAI(...)` was not applied consistently on `complete()`, so `src/detector.py` prepends `SYSTEM_PROMPT` directly into the prompt text.
- **Dense-only retrieval:** Subtle single-line clues (`C1`) and name/kinship aliases (`"Raghav"` vs `"Dad"` in `C7`) can rank low in pure vector search. Adding BM25/hybrid search or query expansion would likely push recall from `5/7` to `7/7`.
- **Optional reranker (`BAAI/bge-reranker-base`):** Kept **OFF** by default in `src/config.py` because the first download is ~1.1 GB and CPU inference adds latency.
- **API availability / rate limits:** Free-tier Gemini models occasionally return temporary `503 UNAVAILABLE` or `429` spikes. `src/detector.py` handles these with exponential backoff and caches successful query results in `results/query_cache.json`.
- **Local Qdrant file lock:** Embedded Qdrant locks `qdrant_data/` to one process at a time, so `src/indexer.py` caches and cleanly closes the client on rebuild/exit.

---

## Deploying to Streamlit Community Cloud

1. Push the repository to GitHub (confirm `.env`, `qdrant_data/`, and `venv/` are excluded via `.gitignore`).
2. Create a new app on [Streamlit Community Cloud](https://share.streamlit.io/) pointing to `app.py`.
3. In **App Settings → Secrets**, add:
   ```toml
   GEMINI_API_KEY = "your_actual_key_here"
   ```
   (`app.py` reads `GEMINI_API_KEY` from `.env`/environment locally or `st.secrets` in the cloud.)
4. **Memory note:** `BAAI/bge-small-en-v1.5` (~130 MB) fits comfortably on Streamlit Community Cloud's free tier; leave `USE_RERANKER = False` in the cloud to stay within RAM limits.
5. On first launch in the cloud, click **Build / Rebuild Index** in the sidebar once to populate the container's local `qdrant_data/` folder.
