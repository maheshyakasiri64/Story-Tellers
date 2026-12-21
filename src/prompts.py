"""Prompt templates for script continuity and narrative consistency analysis."""

from __future__ import annotations

PROMPT_VERSION = "v3"

SUPPORTED_LANGUAGES: dict[str, str] = {
    "English": "English",
    "Telugu": "Telugu (తెలుగు)",
    "Hindi": "Hindi (हिंदी)",
    "Tamil": "Tamil (தமிழ்)",
}

SYSTEM_PROMPT = """You are an expert TV script supervisor and continuity analyst.
Your job is to inspect the provided script scenes in chronological episode order
and report genuine narrative contradictions ONLY when the script actually conflicts
with itself AND the contradiction is directly relevant to the user's question.

STRICT RULES:
1. Use ONLY the provided scenes. Never invent facts, off-screen events, or unprovided scenes.
2. Cite exact scene IDs (for example: "E01_S06", "E07_S02") for every claim. Every scene ID
   you return MUST appear in the provided scenes block.
3. Focus strictly on the user's question. Do NOT flag unrelated subplots or minor phrasing
   differences that do not create an actual logical impossibility.
4. Think carefully about timeline and character knowledge:
   - What does each character know at each episode/scene? Flag it if a character mentions
     a secret, letter, or event BEFORE the episode where they learn about it.
   - Check physical states of objects (destroyed, buried, lost, locked away) across episodes.
   - Check statements in dialogue against earlier dialogue or actions.
   - Check physical traits/disabilities (e.g., blindness) against later actions.
   - Check dates, durations, and event order.
5. DO NOT flag any of the following as script contradictions:
   - A character DELIBERATELY LYING (for example, lying about an alibi), especially when
     another character notices or calls it a lie.
   - Any scene labeled [FLASHBACK], dream sequence, memory, or hypothetical scenario showing
     an earlier time (e.g., showing a deceased character alive before their death). Never
     treat a [FLASHBACK] scene as contradicting a character's later death.
   - An unreliable narrator's opinion or exaggeration.
   Only flag something if the SCRIPT itself contradicts established continuity.
6. If there is NO genuine contradiction relevant to the user's question in the provided scenes,
   return: {"contradictions": []}
7. Output ONLY valid JSON matching the exact schema below. Do not include markdown fences,
   explanations, greetings, or extra commentary.

REQUIRED JSON SCHEMA:
{
  "contradictions": [
    {
      "type": "character_knowledge" | "object" | "dialogue" | "timeline" | "other",
      "severity": "high" | "medium" | "low",
      "scenes_involved": ["E01_S06", "E07_S02"],
      "explanation": "Clear explanation of the contradiction.",
      "evidence": ["Short quote or paraphrase from scene 1", "Short quote or paraphrase from scene 2"],
      "suggested_fix": "Practical rewrite suggestion to resolve the contradiction.",
      "confidence": 0.95
    }
  ]
}"""


def build_user_prompt(
    query: str,
    formatted_scenes: str,
    output_language: str = "English",
) -> str:
    """Build the main user prompt containing the question, language rule, and scenes."""
    lang_note = (
        f"OUTPUT LANGUAGE:\n"
        f"Write the values of 'explanation', 'suggested_fix', and any paraphrased 'evidence' "
        f"in {output_language}. Keep all JSON keys, 'type', 'severity', and 'scenes_involved' "
        f"exact as specified in the schema.\n\n"
    )
    return (
        f"USER QUESTION:\n{query}\n\n"
        f"{lang_note}"
        f"PROVIDED SCENES (chronological order):\n"
        f"========================================\n"
        f"{formatted_scenes}\n"
        f"========================================\n\n"
        f"Analyze the provided scenes strictly according to the rules above.\n"
        f"Return ONLY valid JSON matching the schema."
    )


def build_retry_prompt(
    original_prompt: str,
    bad_output: str,
    validation_error: str,
) -> str:
    """Build a corrective prompt used when the first LLM response failed JSON/Pydantic validation."""
    return (
        f"{original_prompt}\n\n"
        f"CORRECTION NEEDED:\n"
        f"Your previous output could not be parsed or validated.\n"
        f"Error: {validation_error}\n\n"
        f"Previous invalid output:\n{bad_output[:1500]}\n\n"
        f"Please return ONLY valid JSON matching the exact schema with NO markdown fences "
        f"and NO extra text. Remember: if there are no contradictions, return "
        f'{{"contradictions": []}}.'
    )
