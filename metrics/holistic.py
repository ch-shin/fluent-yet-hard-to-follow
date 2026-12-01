"""Holistic LLM readability / coherence / fluency baseline (for comparison against PGS & MBS)."""
from metrics.gemini_client import DEFAULT_PROPOSER_MODEL, generate_json

SYSTEM = """You are a scientific writing evaluator rating a technical passage holistically on 1-5 scales. Return strict JSON only."""

PROMPT = """Rate the following scientific paper passage for a first-year ML graduate student on three 1-5 scales (1 = very poor, 5 = excellent; decimals allowed in 0.5 increments):
- `fluency`: grammatical polish and surface prose smoothness
- `coherence`: logical flow and clarity of connections between ideas
- `readability`: overall ease of comprehension

Passage:
{passage}

Return JSON:
{{"fluency": 4.0, "coherence": 4.0, "readability": 4.0}}"""


def score_holistic(passage: str, *, model: str = DEFAULT_PROPOSER_MODEL) -> dict:
    res = generate_json(PROMPT.format(passage=passage), system=SYSTEM, model=model)
    if isinstance(res, list) and res and isinstance(res[0], dict):
        res = res[0]
    if not isinstance(res, dict):
        res = {}
    return {
        "holistic_fluency": float(res.get("fluency", 0.0)),
        "holistic_coherence": float(res.get("coherence", 0.0)),
        "holistic_readability": float(res.get("readability", 0.0)),
    }
