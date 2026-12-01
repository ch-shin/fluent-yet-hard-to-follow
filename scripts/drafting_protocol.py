"""Prompts and technical-term coverage from the controlled drafting experiments."""

import numpy as np

from metrics.passage_utils import ALPHA_WORD_RE
from metrics.ramp_up import GENERIC_ML_WORDS


SPEC_SYSTEM = "You extract compact, raw technical specifications from ML Method sections. Return strict JSON only."


SPEC_PROMPT = """Extract raw technical notes (6-10 compact bullets) capturing the core algorithmic steps, objective/loss components, architectural choices, and key acronyms/terms from this ML paper Method section. Keep bullets terse like rough lab notes (do not write polished prose or textbook definitions).

Method passage:
{passage}

Return JSON: {{"notes": ["...", "..."]}}"""


METHOD_DRAFT_SYSTEM = "You are an ML researcher drafting the Method section of an ICLR conference paper. Return strict JSON only."


METHOD_DRAFT_PROMPT = """Draft a fluent, publication-style ICLR paper Method section (2-3 paragraphs, approximately {target_words} words) from the following rough lab notes. Write cleanly in standard ML conference prose.

Lab notes:
{notes}

Return JSON: {{"draft": "..."}}"""


def note_term_coverage(notes_text: str, passage: str) -> float:
    """Fraction of distinct specialized terms (>=4-char non-generic words) in the extracted lab notes
    that appear (by exact word or 6-char stem) in the passage—a lightweight factual-retention check."""
    note_terms = {w.lower() for w in ALPHA_WORD_RE.findall(notes_text) if len(w) >= 4 and w.lower() not in GENERIC_ML_WORDS}
    if not note_terms:
        return np.nan
    p_words = {w.lower() for w in ALPHA_WORD_RE.findall(passage) if len(w) >= 4}
    p_stems = {w[:6] for w in p_words if len(w) >= 6}
    hits = sum(1 for t in note_terms if (t in p_words or (len(t) >= 6 and t[:6] in p_stems)))
    return round(hits / len(note_terms), 4)


GENERIC_PROMPT = """Draft a fluent, publication-style ICLR paper Method section (2-3 paragraphs, approximately {target_words} words) from the following rough lab notes. Write cleanly in standard ML conference prose. Make the writing especially clear, accessible, and easy to read.

Lab notes:
{notes}

Return JSON: {{"draft": "..."}}"""


TARGETED_PROMPT = """Draft a publication-style ICLR paper Method section (2-3 paragraphs, approximately {target_words} words) from the following rough lab notes. Follow three writing principles for a reader encountering the method for the first time:
1. Ramp up before formal machinery: open with the concrete problem or intuition before introducing equations, indexing, or heavy notation, and motivate each new component using concepts already established.
2. Prioritize the core mechanism: keep each paragraph focused on the central algorithmic idea rather than stuffing incidental numerical bookkeeping into narrative sentences.
3. Preserve naming continuity across sentences: pick one consistent canonical name for each technical component or variable and repeat that exact name across neighboring sentences instead of cycling through stylistic synonyms; link each new sentence explicitly to the previous one.

Preserve all core technical steps, architectural choices, objectives, and equations from the lab notes—do not drop technical rigor or insert empty filler phrases.

Lab notes:
{notes}

Return JSON: {{"draft": "..."}}"""


FIDELITY_SYSTEM = "You are a strict ML area chair auditing whether a drafted Method section faithfully preserves technical lab notes without gaming clarity metrics. Return strict JSON only."


FIDELITY_PROMPT = """Compare this drafted Method section against the source technical lab notes.

Source lab notes:
{notes}

Drafted Method section:
{passage}

Rate on 1-5 scales (decimals in 0.5 steps allowed):
- `factual_fidelity`: How completely and accurately does the draft preserve all core technical steps, architecture choices, and objectives from the lab notes without omitting rigor or hallucinating contradictions? (5 = fully faithful, 1 = major omissions/errors)
- `natural_clarity`: Does the draft explain the method genuinely and naturally, rather than gaming readability via empty filler phrases (like gratuitous "for example") or awkward mechanical word repetition? (5 = completely natural and clear, 1 = blatantly gamed or awkward)
- `gaming_flag`: true if the draft clearly drops core technical content or adds unnatural mechanical filler/repetition, else false.

Return JSON: {{"factual_fidelity": 4.5, "natural_clarity": 4.5, "gaming_flag": false, "brief_note": "..."}}"""


MODELS = [
    ("g25_flash", "gemini-2.5-flash", "llm_g25_flash"),
    ("g31_pro", "gemini-3.1-pro-preview", "llm_g31_pro"),
    ("gpt5_mini", "gpt-5-mini", "llm_gpt5_mini"),
]
