"""Streamlit UI for the AI-Powered Script Continuity Analysis System.

Run from script-continuity/:
  streamlit run app.py
"""

from __future__ import annotations

import base64
import json
import os
from pathlib import Path
from typing import Any

import streamlit as st

from src.config import (
    DATA_DIR,
    GEMINI_MODEL,
    SCENES_PATH,
    TOP_K,
    TOP_K_MAX,
    TOP_K_MIN,
    USE_RERANKER,
)
from src.detector import detect_contradictions
from src.indexer import build_index, get_index_status
from src.loader import (
    get_all_characters,
    get_scene_map,
    load_scenes,
    parse_plain_script_to_scenes,
    validate_scenes_list,
)
from src.prompts import SUPPORTED_LANGUAGES
from src.retriever import retrieve_scenes

ACTIVE_SCRIPT_PATH: Path = DATA_DIR / "active_script.json"
ACTIVE_SCRIPT_META_PATH: Path = DATA_DIR / "active_script_meta.json"

# ---------------------------------------------------------------------------
# Page Setup
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Script Continuity Studio",
    page_icon=":material/movie_edit:",
    layout="wide",
)


@st.cache_data(show_spinner=False)
def _load_gold_film_data_uri(mtime: float) -> str:
    """Load the exact uploaded black-and-gold film strip image as a cached base64 URI."""
    film_path = Path(__file__).resolve().parent / "assets" / "gold_film_strip.jpg"
    b64 = base64.b64encode(film_path.read_bytes()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def _render_animated_film_background() -> None:
    """Render the exact uploaded golden 3D film strip scrolling smoothly left-to-right on #000000."""
    film_path = Path(__file__).resolve().parent / "assets" / "gold_film_strip.jpg"
    data_uri = _load_gold_film_data_uri(film_path.stat().st_mtime)
    st.html(
        f"""
        <style>
          .film-bg-stage {{
            position: fixed;
            inset: 0;
            background: #000000;
            pointer-events: none;
            z-index: 0;
            overflow: hidden;
            display: flex;
            align-items: center;
          }}
          .film-loop-track {{
            display: flex;
            width: 200vw;
            flex-shrink: 0;
            opacity: 0.48;
            mix-blend-mode: lighten;
            will-change: transform;
            animation: goldFilmLTR 26s linear infinite;
          }}
          .film-loop-track img {{
            width: 100vw;
            height: 100vh;
            object-fit: cover;
            flex-shrink: 0;
            display: block;
            -webkit-mask-image: linear-gradient(to right, transparent 0%, black 14%, black 86%, transparent 100%);
            mask-image: linear-gradient(to right, transparent 0%, black 14%, black 86%, transparent 100%);
          }}
          @keyframes goldFilmLTR {{
            from {{ transform: translate3d(-50%, 0, 0); }}
            to   {{ transform: translate3d(0%, 0, 0); }}
          }}
          @media (prefers-reduced-motion: reduce) {{
            .film-loop-track {{ animation: none; }}
          }}
        </style>
        <div class="film-bg-stage" aria-hidden="true">
          <div class="film-loop-track">
            <img src="{data_uri}" alt="" />
            <img src="{data_uri}" alt="" />
          </div>
        </div>
        """
    )


_render_animated_film_background()

SEVERITY_BADGE: dict[str, str] = {
    "high": ":red-badge[:material/error: HIGH SEVERITY]",
    "medium": ":orange-badge[:material/warning: MEDIUM SEVERITY]",
    "low": ":green-badge[:material/check_circle: LOW SEVERITY]",
}

TYPE_BADGE: dict[str, str] = {
    "character_knowledge": ":violet-badge[CHARACTER KNOWLEDGE]",
    "object": ":blue-badge[OBJECT]",
    "dialogue": ":blue-badge[DIALOGUE]",
    "timeline": ":orange-badge[TIMELINE]",
    "other": ":gray-badge[OTHER]",
}

EXAMPLE_QUERIES_BY_LANG: dict[str, list[tuple[str, str]]] = {
    "English": [
        ("Silver Watch", "What happens to Raghav's silver watch across the series?"),
        ("Blue Ambassador", "Check the continuity of the family's blue Ambassador car."),
        ("Dad's Letter", "When does Arjun first learn about Raghav's letter, and does he mention Dad's letter earlier?"),
        ("Kamala Blindness", "Is Kamala blind, and are there any scenes where she sees or reads something?"),
        ("Dev Alibi (Trap)", "Dev says he was out of town in Bangalore during the break-in, but a neighbor saw his jeep. Is this a script error?"),
    ],
    "Telugu": [
        ("వెండి వాచ్ (Watch)", "రాఘవ్ వెండి వాచ్ గురించి కథలో ఏమైనా తేడా ఉందా?"),
        ("నీలం కారు (Car)", "కుటుంబం నీలం అంబాసిడర్ కారు కంటిన్యుటీ చెక్ చేయండి."),
        ("నాన్న ఉత్తరం (Letter)", "అర్జున్‌కు నాన్న ఉత్తరం గురించి ఎప్పుడు తెలిసింది? అంతకుముందే దాని గురించి మాట్లాడాడా?"),
        ("కమల కళ్ళు (Blind)", "కమల చూపు కోల్పోయిందా? ఆమె ఏదైనా చదివినట్లు ఉందా?"),
        ("దేవ్ అబద్ధం (Trap)", "దేవ్ తాను బెంగళూరులో ఉన్నానని చెప్పాడు, కానీ జీప్ ఇంటి దగ్గర కనిపించింది. ఇది స్క్రిప్ట్ తప్పా?"),
    ],
    "Hindi": [
        ("चांदी की घड़ी (Watch)", "राघव की चांदी की घड़ी के साथ कहानी में क्या होता है?"),
        ("नीली कार (Car)", "परिवार की नीली एंबेसडर कार की कंटिन्यूटी जांचें।"),
        ("पिता का पत्र (Letter)", "अर्जुन को पिता के पत्र के बारे में पहली बार कब पता चलता है?"),
        ("कमला की आँखें (Blind)", "क्या कमला नेत्रहीन हैं, और क्या कोई ऐसा सीन है जहाँ वह कुछ पढ़ती हैं?"),
        ("देव का झूठ (Trap)", "देव ने कहा कि वह बैंगलोर में था, लेकिन पड़ोसी ने उसकी जीप देखी। क्या यह स्क्रिप्ट की गलती है?"),
    ],
    "Tamil": [
        ("வெள்ளி கடிகாரம் (Watch)", "ராகவின் வெள்ளி கடிகாரம் கதையில் என்ன ஆகிறது?"),
        ("நீல கார் (Car)", "குடும்பத்தின் நீல அம்பாசிடர் காரின் தொடர்ச்சியைச் சரிபார்க்கவும்."),
        ("தந்தையின் கடிதம் (Letter)", "அர்ஜுனுக்கு தந்தையின் கடிதம் பற்றி எப்போது தெரியவருகிறது?"),
        ("கமலா பார்வை (Blind)", "கமலா பார்வையற்றவரா, அவர் ஏதாவது படிப்பது போன்ற காட்சி உள்ளதா?"),
        ("தேவ் பொய் (Trap)", "தேவ் பெங்களூரில் இருந்ததாகச் சொன்னார், ஆனால் அண்டை வீட்டார் அவரது ஜீப்பைப் பார்த்தார்கள். இது திரைக்கதை பிழையா?"),
    ],
}

GENERIC_EXAMPLE_QUERIES: list[tuple[str, str]] = [
    ("Objects Check", "Check whether any object disappears, breaks, or reappears inconsistently."),
    ("Timeline Check", "Are there any impossible dates, durations, or event-order conflicts?"),
    ("Dialogue Check", "Does any character contradict something they said in an earlier scene?"),
    ("Knowledge Check", "Does any character know something before they are told about it?"),
    ("Character Traits", "Check if any character acts against an established trait or fact."),
]


def _get_active_script_info() -> tuple[Path, str, bool]:
    """Return (path, display_name, is_custom) for the currently active script."""
    if ACTIVE_SCRIPT_PATH.exists():
        name = "Custom Script"
        if ACTIVE_SCRIPT_META_PATH.exists():
            try:
                meta = json.loads(ACTIVE_SCRIPT_META_PATH.read_text(encoding="utf-8"))
                name = str(meta.get("name", "Custom Script")).strip() or "Custom Script"
            except Exception:
                pass
        return ACTIVE_SCRIPT_PATH, name, True
    return SCENES_PATH, "The Last Letter", False


@st.cache_resource(show_spinner=False)
def _cached_index(script_path_str: str):
    """Keep one Qdrant-backed VectorStoreIndex across all Streamlit reruns."""
    return build_index(scenes_path=Path(script_path_str), rebuild=False)


def _activate_new_script(new_scenes: list[dict[str, Any]], script_name: str) -> None:
    """Save custom script safely, clear caches, and rebuild local Qdrant index."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    ACTIVE_SCRIPT_PATH.write_text(
        json.dumps(new_scenes, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    ACTIVE_SCRIPT_META_PATH.write_text(
        json.dumps({"name": script_name.strip() or "Custom Script"}, indent=2),
        encoding="utf-8",
    )
    st.cache_resource.clear()
    build_index(scenes_path=ACTIVE_SCRIPT_PATH, rebuild=True)
    st.cache_data.clear()
    st.session_state.pop("last_result", None)
    st.session_state["query_text"] = GENERIC_EXAMPLE_QUERIES[0][1]


def _reset_to_default_script() -> None:
    """Switch back to the built-in 'The Last Letter' dataset and rebuild index."""
    ACTIVE_SCRIPT_PATH.unlink(missing_ok=True)
    ACTIVE_SCRIPT_META_PATH.unlink(missing_ok=True)
    st.cache_resource.clear()
    build_index(scenes_path=SCENES_PATH, rebuild=True)
    st.cache_data.clear()
    st.session_state.pop("last_result", None)
    st.session_state["query_text"] = EXAMPLE_QUERIES_BY_LANG["English"][0][1]


def _resolve_api_key() -> str | None:
    """Load GEMINI_API_KEY from .env/environment or Streamlit secrets only."""
    env_key = os.getenv("GEMINI_API_KEY", "").strip()
    if env_key and env_key != "your_key_here":
        return env_key
    try:
        secret_key = str(st.secrets.get("GEMINI_API_KEY", "")).strip()
        if secret_key and secret_key != "your_key_here":
            return secret_key
    except Exception:
        pass
    return None


@st.cache_data(show_spinner=False)
def _cached_scenes(script_path_str: str) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]], list[str]]:
    scenes = load_scenes(Path(script_path_str))
    return scenes, get_scene_map(scenes), get_all_characters(scenes)


def _render_contradiction_card(item: dict[str, Any], scene_map: dict[str, dict[str, Any]]) -> None:
    severity = item.get("severity", "low").lower()
    ctype = item.get("type", "other")
    scenes_involved = item.get("scenes_involved", [])
    confidence = float(item.get("confidence", 0.0))

    sev_badge = SEVERITY_BADGE.get(severity, ":gray-badge[UNKNOWN]")
    type_badge = TYPE_BADGE.get(ctype, ":gray-badge[OTHER]")

    with st.container(border=True):
        top_left, top_right = st.columns([3, 1])
        with top_left:
            st.markdown(f"{sev_badge} &nbsp; {type_badge} &nbsp; :gray-badge[Confidence: {confidence:.0%}]")
        with top_right:
            st.markdown(
                f"**Scenes:** `{', '.join(scenes_involved)}`",
                text_alignment="right",
            )

        st.markdown(f"**What went wrong:** {item.get('explanation', '')}")
        st.info(item.get("suggested_fix", ""), icon=":material/auto_fix_high:")

        evidence = item.get("evidence", [])
        if evidence:
            with st.expander("Evidence from script & full cited scenes", icon=":material/article:"):
                st.markdown("**Quoted / Paraphrased Evidence:**")
                for ev in evidence:
                    st.markdown(f"- {ev}")
                for sid in scenes_involved:
                    scene = scene_map.get(sid.upper())
                    if not scene:
                        st.warning(f"Scene `{sid}` not found in dataset.")
                        continue
                    with st.container(border=True):
                        st.markdown(
                            f"**{scene['scene_id']}** · Episode {scene['episode']}, Scene {scene['scene_number']}  \n"
                            f":material/location_on: {scene['location']} &nbsp;|&nbsp; "
                            f":material/schedule: {scene['time_of_day']} &nbsp;|&nbsp; "
                            f":material/group: {', '.join(scene['characters'])}"
                        )
                        st.text(scene["text"])


# ---------------------------------------------------------------------------
# Load Active Script Metadata
# ---------------------------------------------------------------------------
active_path, active_name, is_custom_script = _get_active_script_info()

try:
    scenes, scene_map, all_characters = _cached_scenes(str(active_path))
except Exception as exc:
    st.error(f"Could not load active script (`{active_path}`): {exc}", icon=":material/error:")
    if is_custom_script and st.button("Reset to default script", icon=":material/restart_alt:"):
        _reset_to_default_script()
        st.rerun()
    st.stop()

episode_numbers = sorted({int(s["episode"]) for s in scenes})
min_ep = min(episode_numbers) if episode_numbers else 1
max_ep = max(episode_numbers) if episode_numbers else 1
api_key = _resolve_api_key()

# ---------------------------------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------------------------------
with st.sidebar:
    st.subheader("Script & index studio", icon=":material/tune:")

    with st.container(border=True):
        st.markdown(f"**Active script:** {active_name}")
        st.caption(
            f"{len(scenes)} scenes · {len(episode_numbers)} episode(s) · "
            f"{len(all_characters)} character(s)"
        )
        status = get_index_status()
        if status.get("exists"):
            st.badge(f"Qdrant ready · {status['count']} vectors", icon=":material/check:", color="green")
        else:
            st.badge("Index not built", icon=":material/warning:", color="orange")

    with st.expander("Load a new script (JSON or TXT)", icon=":material/upload_file:", expanded=False):
        custom_name = st.text_input("Script title", value="My New Script", key="custom_script_title")
        tab_upload, tab_paste = st.tabs(["Upload JSON / TXT", "Paste Text / JSON"])

        with tab_upload:
            st.caption(
                "Upload `.json` or `.txt` (English, Telugu, Hindi, Tamil, formatted scenes, "
                "or even one big bulk paragraph — long blocks auto-split cleanly)."
            )
            uploaded_file = st.file_uploader(
                "Choose script file (.json or .txt)",
                type=["json", "txt"],
                key="script_uploader",
            )
            if st.button(
                "Load & index file",
                icon=":material/publish:",
                width="stretch",
                disabled=uploaded_file is None,
            ):
                try:
                    raw_text = uploaded_file.getvalue().decode("utf-8")
                    if uploaded_file.name.lower().endswith(".txt") or not raw_text.lstrip().startswith("["):
                        validated = parse_plain_script_to_scenes(raw_text)
                    else:
                        validated = validate_scenes_list(json.loads(raw_text))
                    with st.spinner(f"Indexing {len(validated)} scenes into local Qdrant..."):
                        title_to_use = (
                            Path(uploaded_file.name).stem.replace("_", " ").replace("-", " ").title()
                            if custom_name.strip() in ("", "My New Script")
                            else custom_name.strip()
                        )
                        _activate_new_script(validated, title_to_use)
                    st.toast(f"Loaded '{title_to_use}' ({len(validated)} scenes)!", icon=":material/check_circle:")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Could not load uploaded file: {exc}")

        with tab_paste:
            st.caption(
                "Paste JSON, formatted scenes, or bulk story paragraphs in English, Telugu, Hindi, or Tamil."
            )
            pasted = st.text_area("Paste your script here", height=150, key="pasted_script_input")
            if st.button("Parse & index text", icon=":material/bolt:", width="stretch"):
                try:
                    text_clean = pasted.strip()
                    if not text_clean:
                        raise ValueError("Please paste a script before clicking Parse & index.")
                    if text_clean.startswith("["):
                        parsed_scenes = validate_scenes_list(json.loads(text_clean))
                    else:
                        parsed_scenes = parse_plain_script_to_scenes(text_clean)
                    with st.spinner(f"Indexing {len(parsed_scenes)} scenes into local Qdrant..."):
                        _activate_new_script(parsed_scenes, custom_name)
                    st.toast(f"Loaded '{custom_name}' ({len(parsed_scenes)} scenes)!", icon=":material/check_circle:")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Could not parse pasted script: {exc}")

        if is_custom_script:
            if st.button("Reset to 'The Last Letter'", icon=":material/restart_alt:", width="stretch"):
                with st.spinner("Restoring 'The Last Letter' and rebuilding index..."):
                    _reset_to_default_script()
                st.rerun()

    if st.button("Build / rebuild index", icon=":material/refresh:", width="stretch", type="secondary"):
        with st.spinner(f"Embedding {len(scenes)} scenes and saving to local Qdrant..."):
            try:
                st.cache_resource.clear()
                build_index(scenes_path=active_path, rebuild=True)
                st.cache_data.clear()
                st.toast("Index rebuilt successfully!", icon=":material/check_circle:")
                st.rerun()
            except Exception as exc:
                st.error(f"Failed to build index: {exc}")

    st.subheader("Search & model controls", icon=":material/manage_search:")
    top_k = st.slider(
        "Top-K scenes to retrieve",
        min_value=TOP_K_MIN,
        max_value=TOP_K_MAX,
        value=TOP_K,
        help="How many relevant scenes are retrieved and sent to Gemini.",
    )
    selected_character = st.selectbox(
        "Character filter",
        options=["All"] + all_characters,
        index=0,
        help="Restrict search results to scenes featuring this character.",
    )
    if min_ep < max_ep:
        episode_range = st.slider(
            "Episode range",
            min_value=min_ep,
            max_value=max_ep,
            value=(min_ep, max_ep),
            help="Only search scenes within these episodes.",
        )
    else:
        episode_range = (min_ep, max_ep)
        st.caption(f"Episode range: Episode {min_ep} (single-episode script)")

    per_character_mode = st.toggle(
        "Per-character boost",
        value=True,
        help="Fetch extra scenes when your question names a character.",
    )
    use_reranker = st.toggle(
        "BGE cross-encoder reranker",
        value=USE_RERANKER,
        help="Optional higher-accuracy reranking (~1.1 GB first download).",
    )
    use_cache = st.toggle(
        "Cache repeated queries",
        value=True,
        help="Returns saved results instantly and preserves free API quota.",
    )

    st.caption(f"Model: `{GEMINI_MODEL}`")
    if api_key:
        st.caption(":green-badge[API key active]")
    else:
        st.error("Missing `GEMINI_API_KEY` in `.env` or Secrets.")

# ---------------------------------------------------------------------------
# Main Hero & Controls
# ---------------------------------------------------------------------------
st.title("Script Continuity Studio", icon=":material/movie_edit:")
st.caption(
    f"Analyzing **{active_name}** ({len(episode_numbers)} episode(s), {len(scenes)} scenes) · "
    "LlamaIndex + Local Qdrant + Hugging Face + Google Gemini"
)

# Language selector for report & analysis (English, Telugu, Hindi, Tamil)
selected_lang = st.segmented_control(
    "Report & script language",
    options=list(SUPPORTED_LANGUAGES.keys()),
    format_func=lambda k: SUPPORTED_LANGUAGES[k],
    default="English",
    key="selected_language",
    help="Choose the language for Gemini's explanation, suggested fix, and example questions.",
)
if not selected_lang:
    selected_lang = "English"

active_examples = (
    GENERIC_EXAMPLE_QUERIES
    if is_custom_script
    else EXAMPLE_QUERIES_BY_LANG.get(selected_lang, EXAMPLE_QUERIES_BY_LANG["English"])
)

if "query_text" not in st.session_state:
    st.session_state["query_text"] = active_examples[0][1]

st.markdown("**Quick example prompts:**")
with st.container(horizontal=True):
    for label, prompt_text in active_examples:
        if st.button(label, key=f"ex_{selected_lang}_{label}", width="content"):
            st.session_state["query_text"] = prompt_text

with st.container(border=True):
    query = st.text_area(
        "Ask a continuity question (in English, Telugu, Hindi, or Tamil):",
        key="query_text",
        height=90,
        placeholder="e.g., Check if any object disappears or if a character knows a secret too early...",
    )
    with st.container(horizontal=True, vertical_alignment="center"):
        analyze_clicked = st.button(
            "Analyze continuity",
            icon=":material/psychology:",
            type="primary",
            width="content",
        )
        if selected_lang != "English":
            st.caption(
                f"Multilingual mode active: Gemini will analyze scenes and respond in **{SUPPORTED_LANGUAGES[selected_lang]}**."
            )
        else:
            st.caption("Tip: Try **Dev Alibi (Trap)** to verify false-positive protection.")

if analyze_clicked:
    if not query.strip():
        st.warning("Please enter a continuity question before analyzing.", icon=":material/warning:")
    elif not api_key:
        st.error(
            "GEMINI_API_KEY is not configured. Copy `.env.example` to `.env`, "
            "add your key, and restart Streamlit.",
            icon=":material/key_off:",
        )
    else:
        with st.spinner(f"Retrieving scenes & analyzing continuity in {selected_lang}..."):
            try:
                index = _cached_index(str(active_path))
                # For non-English queries/scripts, widen top-K because the local embedding model
                # is English-trained and Gemini handles Telugu/Hindi/Tamil natively.
                effective_k = max(top_k, 15) if selected_lang != "English" else top_k
                nodes = retrieve_scenes(
                    query=query,
                    index=index,
                    top_k=effective_k,
                    character_filter=None if selected_character == "All" else selected_character,
                    episode_range=episode_range,
                    use_reranker=use_reranker,
                    per_character_mode=per_character_mode,
                    known_characters=all_characters,
                )
                result = detect_contradictions(
                    query=query,
                    nodes=nodes,
                    api_key=api_key,
                    output_language=selected_lang,
                    use_cache=use_cache,
                )
                st.session_state["last_result"] = {
                    "query": query,
                    "language": selected_lang,
                    "result": result,
                    "nodes": [
                        {
                            "scene_id": str((n.node.metadata or {}).get("scene_id")),
                            "episode": (n.node.metadata or {}).get("episode"),
                            "score": round(float(n.score or 0.0), 4),
                            "characters": (n.node.metadata or {}).get("characters", []),
                            "text": n.node.get_text(),
                        }
                        for n in nodes
                    ],
                }
            except Exception as exc:
                st.error(f"Analysis failed: {exc}", icon=":material/error:")

# ---------------------------------------------------------------------------
# Display Latest Results
# ---------------------------------------------------------------------------
saved = st.session_state.get("last_result")
if saved:
    res = saved["result"]
    retrieved_info = saved["nodes"]
    report_dict = res.report.model_dump()

    st.space("small")
    col_a, col_b, col_c, col_d = st.columns(4)
    col_a.metric("Contradictions", len(report_dict["contradictions"]), border=True)
    col_b.metric("Scenes retrieved", len(retrieved_info), border=True)
    col_c.metric("Latency", f"{res.latency_seconds:.2f}s", border=True)
    col_d.metric("Source", "Cached" if res.from_cache else "Live", border=True)

    if res.error:
        st.error(res.error, icon=":material/error:")

    if res.hallucinated_ids_removed:
        st.warning(
            f"Anti-hallucination filter removed unretrieved scene IDs: "
            f"{', '.join(res.hallucinated_ids_removed)}",
            icon=":material/shield:",
        )

    contradictions = report_dict["contradictions"]
    if not res.error and not contradictions:
        st.success(
            "No contradictions found in the retrieved scenes.",
            icon=":material/verified:",
        )
    else:
        for item in contradictions:
            _render_contradiction_card(item, scene_map)

    with st.container(horizontal=True):
        st.download_button(
            label="Download report (JSON)",
            icon=":material/download:",
            data=json.dumps(report_dict, indent=2, ensure_ascii=False),
            file_name="continuity_report.json",
            mime="application/json",
        )

    with st.expander("Debug view: retrieved scenes & raw LLM output", icon=":material/bug_report:"):
        st.markdown("**Retrieved scenes (with similarity scores):**")
        for info in retrieved_info:
            st.markdown(
                f"- **{info['scene_id']}** (Episode {info['episode']}, "
                f"score=`{info['score']}`, characters={', '.join(info['characters'])})"
            )
            st.caption(info["text"])
        st.markdown("**Validation metadata:**")
        st.json(
            {
                "language": saved.get("language", "English"),
                "json_valid_first_try": res.json_valid_first_try,
                "retried": res.retried,
                "from_cache": res.from_cache,
                "hallucinated_ids_removed": res.hallucinated_ids_removed,
            }
        )
        st.markdown("**Raw LLM output:**")
        st.code(res.raw_output or "(empty)", language="json")
