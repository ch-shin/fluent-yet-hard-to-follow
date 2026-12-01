"""Point 3 (Signal vs. Noise) detail-clutter metrics: deterministic TriviaRate and two-pass ClutterRatio."""
import json
import re

from metrics.gemini_client import DEFAULT_PROPOSER_MODEL, DEFAULT_VERIFIER_MODEL, generate_json
from metrics.passage_utils import Sentence, WORD_RE, format_numbered_passage, split_sentences

# Category A: random seed & routine statistical reporting cues
STAT_SEED_PATTERNS = [
    ("seed_rng", re.compile(r"\b(?:random\s+seeds?|seeds?\s*(?:=|of|:)?\s*\d+|across\s+\d+\s+seeds?|fixed\s+seed|random\s+state|rng)\b", re.I)),
    ("p_value", re.compile(r"(?:\bp[-\s]?values?\b|\bp\s*[=<>≤≥]\s*0?\.\d+|\bp\s*<\s*10\^?[-−]\d+)", re.I)),
    ("stat_test", re.compile(r"\b(?:t-?tests?|wilcoxon|mann-?whitney|paired\s+test|bonferroni|statistically\s+significant)\b", re.I)),
    ("conf_int", re.compile(r"\b(?:confidence\s+intervals?|\d+%\s*ci\b|\bci\s*[:=]\s*\[|standard\s+errors?\s+of\s+the\s+mean|\bsem\b)", re.I)),
]

# Category B: low-level training, hyperparameter, and compute/hardware trivia
HYPER_COMPUTE_PATTERNS = [
    ("epochs", re.compile(r"\b(?:\d+\s+epochs?|epochs?\s*(?:=|of|:)?\s*\d+|for\s+\d+\s+training\s+steps?)\b", re.I)),
    ("batch_size", re.compile(r"\b(?:batch\s+sizes?|mini-?batch\s+size)\b", re.I)),
    ("learning_rate", re.compile(r"\b(?:learning\s+rates?|\blr\s*[=:]\s*[\d.e-]+|adamw?|weight\s+decay|warmup\s+steps?|cosine\s+(?:annealing|decay|schedule))\b", re.I)),
    ("hardware_time", re.compile(r"\b(?:gpus?|a100s?|h100s?|v100s?|rtx\s*\d{3,4}|tpus?|nvidia|cuda|wall-?clock|gpu[-\s]?hours?|pytorch|jax|tensorflow)\b", re.I)),
]

SUBSTANTIVE_SUBTYPES = {"stat_seed_trivia", "hyperparam_compute_trivia", "substantive_filler"}


def compute_trivia_rate(passage: str, sentences: list[Sentence] | None = None) -> dict:
    """Deterministic TriviaRate: low-leverage statistical/seed & hyperparameter/compute cues."""
    if sentences is None:
        sentences = split_sentences(passage)
    n_words = len(WORD_RE.findall(passage or ""))
    n_sents = len(sentences)
    scale = 100.0 / max(n_words, 1)

    stat_hits, hyper_hits = [], []
    for name, pat in STAT_SEED_PATTERNS:
        for m in pat.finditer(passage or ""):
            stat_hits.append((name, m.group(0)))
    for name, pat in HYPER_COMPUTE_PATTERNS:
        for m in pat.finditer(passage or ""):
            hyper_hits.append((name, m.group(0)))

    stat_sents = 0
    hyper_sents = 0
    any_sents = 0
    for s in sentences:
        has_stat = any(pat.search(s.text) for _, pat in STAT_SEED_PATTERNS)
        has_hyper = any(pat.search(s.text) for _, pat in HYPER_COMPUTE_PATTERNS)
        stat_sents += int(has_stat)
        hyper_sents += int(has_hyper)
        any_sents += int(has_stat or has_hyper)

    n_stat = len(stat_hits)
    n_hyper = len(hyper_hits)
    n_total = n_stat + n_hyper

    return {
        "trivia_word_count": n_words,
        "trivia_n_sentences": n_sents,
        "trivia_total_hits": n_total,
        "trivia_stat_seed_hits": n_stat,
        "trivia_hyper_compute_hits": n_hyper,
        "trivia_per_100_words": round(n_total * scale, 3),
        "trivia_stat_seed_per_100w": round(n_stat * scale, 3),
        "trivia_hyper_compute_per_100w": round(n_hyper * scale, 3),
        "trivia_sentence_share": round(any_sents / max(n_sents, 1), 4),
        "trivia_stat_sent_share": round(stat_sents / max(n_sents, 1), 4),
        "trivia_hyper_sent_share": round(hyper_sents / max(n_sents, 1), 4),
        "trivia_matched_examples": [txt for _, txt in (stat_hits + hyper_hits)[:8]],
    }


CLUTTER_PROPOSER_SYSTEM = """You are a rigorous scientific-writing analyst auditing signal-to-noise ratio in ML paper prose.
Classify EVERY sentence into exactly one role:
- CORE: introduces or defines a concept/notation, states an algorithmic/theoretical mechanism, states problem motivation, or reports a primary empirical finding or limitation.
- SUPPORT: gives a helpful concrete example, intuition, clarifying contrast, or necessary experimental grounding that helps the reader understand WHY or HOW the method works.
- TRIVIA_NOISE: low-leverage clutter that interrupts or dilutes understanding of the core mechanism. Classify its subtype carefully:
  * "stat_seed_trivia": routine random-seed listings, boilerplate p-value/confidence-interval dumps not central to the claim.
  * "hyperparam_compute_trivia": minor optimizer/batch/lr/epoch/GPU/A100/wall-clock minutiae that belong in an appendix/table.
  * "substantive_filler": verbose, vacuous, or repetitive framing/restatement prose ("Furthermore, this comprehensive framework seamlessly integrates...") adding zero new conceptual or empirical point.
  * "navigational_pointer": short purely navigational cross-references ("See Appendix A for details", "Figure 2 illustrates this", "We evaluate this in Section 4").
Be calibrated: do NOT tag genuine technical specifications, equations, key architectural choices, or load-bearing statistical claims as TRIVIA_NOISE.
Return strict JSON only."""

CLUTTER_PROPOSER_PROMPT = """Section type: {section}

Passage (numbered sentences):
{numbered}

Tag EVERY sentence S1..S{n_sents} with `role` ("CORE", "SUPPORT", or "TRIVIA_NOISE"), `clutter_subtype` (one of "none", "stat_seed_trivia", "hyperparam_compute_trivia", "substantive_filler", "navigational_pointer"), and a 1-sentence `reason`.

Return JSON:
{{
  "sentences": [
    {{
      "sentence_id": 1,
      "role": "CORE",
      "clutter_subtype": "none",
      "reason": "..."
    }}
  ]
}}"""

CLUTTER_VERIFIER_SYSTEM = """You are an independent, strict verifier auditing sentences flagged as TRIVIA_NOISE in an ML paper.
Your job is to protect genuinely load-bearing details from false positives AND confirm the exact clutter subtype!
Keep `verified_trivia_noise: true` ONLY if removing or moving that sentence to an appendix/footnote would NOT break understanding of the core method, mechanism, or central scientific claim.
Set `verified_trivia_noise: false` (downgrade to CORE or SUPPORT) if the detail is genuinely load-bearing — e.g., if the paper's core contribution IS about seed variance, statistical testing, batch-size scaling, or compute efficiency, OR if the sentence bridges neighboring claims.
Also confirm `verified_subtype` as one of "stat_seed_trivia", "hyperparam_compute_trivia", "substantive_filler", "navigational_pointer" (or "none" if rejected).
Return strict JSON only."""

CLUTTER_VERIFIER_PROMPT = """Section type: {section}

Passage (numbered sentences):
{numbered}

Sentences proposed as TRIVIA_NOISE to audit:
{flagged_json}

For EACH proposed sentence, return `verified_trivia_noise` (true/false), `final_role` ("TRIVIA_NOISE", "SUPPORT", or "CORE"), `verified_subtype`, and a concise 1-sentence `reason`.

Return JSON:
{{
  "verified": [
    {{
      "sentence_id": 1,
      "verified_trivia_noise": true,
      "final_role": "TRIVIA_NOISE",
      "verified_subtype": "stat_seed_trivia",
      "reason": "..."
    }}
  ]
}}"""


def score_clutter(
    passage: str,
    *,
    section: str = "method",
    sentences: list[Sentence] | None = None,
    proposer_model: str = DEFAULT_PROPOSER_MODEL,
    verifier_model: str = DEFAULT_VERIFIER_MODEL,
) -> dict:
    """Two-pass ClutterRatio separating substantive clutter (stat/seed + hyperparam + filler) from navigational pointers."""
    if sentences is None:
        sentences = split_sentences(passage)
    n_sents = len(sentences)
    if n_sents == 0:
        return {
            "clutter_ratio": None,
            "substantive_clutter_ratio": None,
            "nav_pointer_ratio": None,
            "proposer_clutter_ratio": None,
            "n_sentences": 0,
            "n_proposer_trivia": 0,
            "n_verified_trivia": 0,
            "n_substantive_trivia": 0,
            "n_nav_pointers": 0,
            "subtypes": {},
            "sentences": [],
        }

    numbered = format_numbered_passage(sentences)
    p1 = generate_json(
        CLUTTER_PROPOSER_PROMPT.format(section=section, numbered=numbered, n_sents=n_sents),
        system=CLUTTER_PROPOSER_SYSTEM,
        model=proposer_model,
    )
    raw_list = p1 if isinstance(p1, list) else (p1.get("sentences") or [])
    by_id = {}
    for item in raw_list:
        try:
            sid = int(item["sentence_id"])
            if 1 <= sid <= n_sents:
                role = str(item.get("role", "CORE")).upper()
                if role not in ("CORE", "SUPPORT", "TRIVIA_NOISE"):
                    role = "CORE"
                by_id[sid] = {
                    "sentence_id": sid,
                    "proposer_role": role,
                    "clutter_subtype": item.get("clutter_subtype", "none"),
                    "proposer_reason": item.get("reason", ""),
                }
        except (KeyError, TypeError, ValueError):
            continue

    all_sents = [
        by_id.get(i, {"sentence_id": i, "proposer_role": "CORE", "clutter_subtype": "none", "proposer_reason": ""})
        for i in range(1, n_sents + 1)
    ]
    flagged = [s for s in all_sents if s["proposer_role"] == "TRIVIA_NOISE"]

    ver_map = {}
    if flagged:
        p2 = generate_json(
            CLUTTER_VERIFIER_PROMPT.format(
                section=section,
                numbered=numbered,
                flagged_json=json.dumps(flagged, ensure_ascii=False, indent=2),
            ),
            system=CLUTTER_VERIFIER_SYSTEM,
            model=verifier_model,
        )
        v_list = p2 if isinstance(p2, list) else (p2.get("verified") or [])
        for v in v_list:
            try:
                ver_map[int(v["sentence_id"])] = v
            except (KeyError, TypeError, ValueError):
                continue

    final_sents = []
    subtypes = {}
    n_substantive = 0
    n_nav = 0
    for s in all_sents:
        sid = s["sentence_id"]
        if sid in ver_map:
            v = ver_map[sid]
            is_noise = bool(v.get("verified_trivia_noise", False))
            f_role = "TRIVIA_NOISE" if is_noise else str(v.get("final_role", "SUPPORT")).upper()
            if f_role not in ("CORE", "SUPPORT", "TRIVIA_NOISE"):
                f_role = "SUPPORT"
            st = str(v.get("verified_subtype") or s["clutter_subtype"] or "substantive_filler") if is_noise else "none"
            if is_noise:
                subtypes[st] = subtypes.get(st, 0) + 1
                if st == "navigational_pointer":
                    n_nav += 1
                else:
                    n_substantive += 1
            final_sents.append({**s, "final_role": f_role, "verified_subtype": st, "verifier_reason": v.get("reason", "")})
        else:
            f_role = "SUPPORT" if s["proposer_role"] == "TRIVIA_NOISE" else s["proposer_role"]
            final_sents.append({**s, "final_role": f_role, "verified_subtype": "none", "verifier_reason": ""})

    n_prop = len(flagged)
    n_ver = n_substantive + n_nav
    return {
        "clutter_ratio": round(n_ver / n_sents, 4),
        "substantive_clutter_ratio": round(n_substantive / n_sents, 4),
        "nav_pointer_ratio": round(n_nav / n_sents, 4),
        "proposer_clutter_ratio": round(n_prop / n_sents, 4),
        "n_sentences": n_sents,
        "n_proposer_trivia": n_prop,
        "n_verified_trivia": n_ver,
        "n_substantive_trivia": n_substantive,
        "n_nav_pointers": n_nav,
        "subtypes": subtypes,
        "sentences": final_sents,
    }


# --- Locked Iteration-2 deterministic prose-clutter detectors (Index 2: Fluff & Clutter) ---
INLINE_STAT_PAREN_RE = re.compile(
    r"\([^)]{0,70}(?:±|\+/-|\bp\s*[=<>≤≥]|ci\b|seed|sd\s*=|std\s*=|\bd\s*=|r\s*=|\d+\.\d+%)[^)]{0,70}\)",
    re.I,
)
PROSE_NUM_DUMP_RE = re.compile(r"(?:\b\d+\.\d+%?|\b\d+%|\b\d+(?:\.\d+)?e[-+]\d+\b|±\s*\d+(?:\.\d+)?)", re.I)


def compute_inline_paren_clutter(text: str) -> float:
    """Inline parenthetical statistical/numeric dumps per 100 words."""
    n_words = max(len(WORD_RE.findall(text or "")), 1)
    return round(len(INLINE_STAT_PAREN_RE.findall(text or "")) * (100.0 / n_words), 3)


def compute_prose_num_dump(text: str) -> float:
    """Dense decimal/percentage/scientific numbers embedded in narrative prose per 100 words."""
    n_words = max(len(WORD_RE.findall(text or "")), 1)
    return round(len(PROSE_NUM_DUMP_RE.findall(text or "")) * (100.0 / n_words), 3)
