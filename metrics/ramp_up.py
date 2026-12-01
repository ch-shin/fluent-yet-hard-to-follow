"""Index 1 (No Ramp-Up) deterministic detectors:
  - Clean undefined acronym rate (stripped of backmatter/headers, symmetric 2018-2027 allowlist)
  - Missing definitional scaffolding rate (1 - share of sentences with defining/scoping cues)
  - Legacy premature_term_rate export for backward compatibility
"""
import re

from metrics.passage_utils import Sentence, split_sentences
from metrics.section_parser import (
    ACRONYM_RE,
    COMMON_ACRONYMS,
    compute_premature_term_rate,
    compute_undefined_acronym_rate,
    strip_backmatter_and_headers,
)

PAREN_ACR_RE = re.compile(r"\(([A-Z][A-Z0-9]{1,5})\)")
DEF_EQ_ACR_RE = re.compile(r"\b([A-Z][A-Z0-9]{1,5})\s*\([A-Za-z][^)]{3,80}\)")
DEF_SCAFFOLD_RE = re.compile(
    r"\b(?:defined\s+as|we\s+define|denotes?|denoted\s+by|refers?\s+to|known\s+as|called|"
    r"termed|namely|i\.e\.|specifically|let\s+[A-Za-z\\]|where\s+[A-Za-z\\]|"
    r"for\s+example|e\.g\.|intuitively|formally|recall\s+that|suppose\s+that)\b",
    re.I,
)


def compute_clean_acronym_rate(passage: str, prior_context: str = "", already_clean: bool = False) -> tuple[float | None, int]:
    """Fast O(N) clean undefined acronym rate on main-body or section prose."""
    txt = passage if already_clean else strip_backmatter_and_headers(passage)
    pref = (prior_context + " " + txt) if prior_context else txt
    defined = set(PAREN_ACR_RE.findall(pref)) | set(DEF_EQ_ACR_RE.findall(pref))
    acrs = [a for a in set(ACRONYM_RE.findall(txt)) if a not in COMMON_ACRONYMS]
    if not acrs:
        return None, 0
    n_undef = sum(1 for a in acrs if a not in defined)
    return round(n_undef / len(acrs), 4), len(acrs)


def compute_inv_def_scaffold(passage: str, sentences: list[Sentence] | None = None) -> float | None:
    """Missing definitional scaffolding: 1 - share of sentences with definitional/scoping cues."""
    if sentences is None:
        sentences = split_sentences(passage)
    if len(sentences) < 2:
        return None
    n_def = sum(1 for s in sentences if DEF_SCAFFOLD_RE.search(s.text) or PAREN_ACR_RE.search(s.text))
    return round(1.0 - (n_def / len(sentences)), 4)


__all__ = [
    "compute_clean_acronym_rate",
    "compute_inv_def_scaffold",
    "compute_premature_term_rate",
    "compute_undefined_acronym_rate",
]


EXAMPLE_INTUITION_RE = re.compile(
    r"\b(?:for\s+example|for\s+instance|e\.g\.|intuitively|intuition|consider\s+(?:a|the|an)|"
    r"suppose\s+(?:that|we)|concretely|to\s+illustrate|as\s+an\s+example|analogous(?:ly)?|"
    r"informally|roughly\s+speaking|in\s+other\s+words|that\s+is,|specifically)\b",
    re.I,
)


def compute_inv_examples(intro_txt: str, method_txt: str) -> float | None:
    """Missing concrete examples & intuition bridges across Introduction + Method sentences."""
    sents = (split_sentences(intro_txt) if intro_txt else []) + (split_sentences(method_txt) if method_txt else [])
    if len(sents) < 5:
        return None
    n_ex = sum(1 for s in sents if EXAMPLE_INTUITION_RE.search(s.text))
    return round(1.0 - (n_ex / len(sents)), 4)


def compute_intro_complexity(intro_txt: str, min_len: int = 9) -> float | None:
    """Intro cold-start technical density: share of long (>=9-char) alphabetic words in Introduction."""
    from metrics.passage_utils import ALPHA_WORD_RE

    toks = [w for w in ALPHA_WORD_RE.findall(intro_txt or "") if len(w) > 1]
    if len(toks) < 15:
        return None
    return round(sum(1 for w in toks if len(w) >= min_len) / len(toks), 4)


# --- Finalized Iteration-4 P1-Opt3 detectors (No Ramp-Up) ---
FUNCTION_WORDS = {
    "the", "a", "an", "of", "to", "in", "for", "on", "with", "at", "by", "from", "as", "into",
    "about", "through", "over", "after", "before", "between", "under", "during", "without", "within",
    "and", "or", "but", "nor", "so", "yet", "if", "because", "while", "although", "though", "unless",
    "until", "whereas", "whether", "that", "which", "who", "whom", "whose", "where", "when", "why", "how",
    "this", "these", "those", "it", "its", "they", "them", "their", "we", "us", "our", "he", "she", "you",
    "is", "are", "was", "were", "be", "been", "being", "have", "has", "had", "do", "does", "did",
    "can", "could", "may", "might", "will", "would", "shall", "should", "must",
    "not", "no", "all", "any", "each", "every", "both", "few", "more", "most", "some", "such", "only",
    "very", "also", "just", "than", "then", "there", "here", "out", "up", "down", "off", "again",
}

GENERIC_ML_WORDS = {
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were", "have", "has", "had",
    "can", "may", "will", "would", "could", "should", "into", "over", "under", "between", "through",
    "each", "both", "all", "any", "some", "many", "more", "most", "other", "such", "than", "then",
    "when", "where", "which", "while", "also", "only", "just", "very", "well", "even", "still",
    "our", "their", "its", "these", "those", "here", "there", "using", "used", "use", "uses",
    "paper", "section", "figure", "table", "equation", "algorithm", "appendix", "work", "study",
    "method", "methods", "approach", "model", "models", "framework", "system", "task", "tasks",
    "data", "dataset", "datasets", "training", "train", "trained", "test", "testing", "input",
    "inputs", "output", "outputs", "feature", "features", "layer", "layers", "network", "networks",
    "learning", "learn", "learned", "loss", "function", "functions", "objective", "optimization",
    "optimize", "gradient", "gradients", "parameter", "parameters", "weight", "weights", "vector",
    "matrix", "space", "distribution", "probability", "sample", "samples", "sampling", "step",
    "steps", "time", "state", "states", "action", "actions", "value", "values", "score", "scores",
    "performance", "results", "result", "experiments", "experimental", "evaluation", "evaluate",
    "baseline", "baselines", "benchmark", "benchmarks", "accuracy", "error", "rate", "size",
    "number", "set", "sets", "given", "show", "shown", "shows", "propose", "proposed", "present",
    "introduce", "introduced", "define", "defined", "compute", "computed", "obtain", "obtained",
    "achieve", "achieved", "improve", "improved", "based", "different", "similar", "new", "first",
    "second", "two", "three", "one", "large", "small", "high", "low", "simple", "standard",
    "general", "specific", "particular", "following", "above", "below", "however", "therefore",
    "thus", "hence", "furthermore", "moreover", "note", "consider", "let", "suppose", "assume",
    "denote", "represent", "represents", "representation", "representations", "information",
    "process", "problem", "solution", "analysis", "theory", "proof", "theorem", "lemma",
    "example", "case", "setting", "settings", "details", "design", "structure", "form", "order",
    "level", "point", "points", "term", "terms", "pair", "pairs", "sequence", "token", "tokens",
    "image", "images", "text", "language", "graph", "node", "nodes", "edge", "edges", "class",
    "classes", "label", "labels", "target", "source", "domain", "policy", "reward", "agent",
}

DEF_INTRO_RE = re.compile(
    r"\b(?:defined\s+as|we\s+define|is\s+defined|denotes?|denoted\s+by|refers?\s+to|"
    r"known\s+as|called|termed|namely|i\.e\.|let\s+[A-Za-z\\]|where\s+[A-Za-z\\]|"
    r"which\s+(?:is|are|measures?|computes?|represents?|captures?|maps?|controls?))\b",
    re.I,
)
INTUITION_EX_RE = re.compile(
    r"\b(?:for\s+example|for\s+instance|e\.g\.|intuitively|intuition|consider\s+(?:a|the|an)|"
    r"suppose\s+(?:that|we)|concretely|to\s+illustrate|as\s+an\s+example|analogous(?:ly)?|"
    r"informally|roughly\s+speaking|in\s+other\s+words|that\s+is,|specifically|"
    r"recall\s+that|motivated\s+by|the\s+key\s+idea|high-level\s+idea|to\s+understand)\b",
    re.I,
)
PAREN_DEF_ANY_RE = re.compile(r"\(([A-Z][A-Z0-9]{1,5})\)|\b([A-Z][A-Z0-9]{1,5})\s*\([A-Za-z][^)]{3,70}\)")


def compute_pedagogical_scaffolding_deficit(txt: str) -> float | None:
    """1 - share of sentences containing definitional, notation-intro, example, or intuition cues."""
    sents = split_sentences(txt or "")
    if len(sents) < 3:
        return None
    n_scaf = sum(1 for s in sents if DEF_INTRO_RE.search(s.text) or INTUITION_EX_RE.search(s.text) or PAREN_DEF_ANY_RE.search(s.text))
    return round(1.0 - (n_scaf / len(sents)), 4)


def compute_intuition_deficit(intro_txt: str, meth_txt: str) -> float | None:
    """1 - share of Intro+Method sentences offering concrete examples, intuition, or framing."""
    sents = (split_sentences(intro_txt) if intro_txt else []) + (split_sentences(meth_txt) if meth_txt else [])
    if len(sents) < 5:
        return None
    n_int = sum(1 for s in sents if INTUITION_EX_RE.search(s.text))
    return round(1.0 - (n_int / len(sents)), 4)


def compute_lexical_density(txt: str) -> float | None:
    """Halliday (1985) Lexical Density: 1 - function-word share over alphabetic words (concept packing)."""
    from metrics.passage_utils import ALPHA_WORD_RE

    toks = [w.lower() for w in ALPHA_WORD_RE.findall(txt or "")]
    if len(toks) < 30:
        return None
    n_func = sum(1 for w in toks if w in FUNCTION_WORDS)
    return round(1.0 - (n_func / len(toks)), 4)


def compute_opening_concept_burst(txt: str, n_toks: int = 80) -> float | None:
    """Length-fixed Cold-Start Concept Burst: distinct specialized domain terms in the first 80 alphabetic words."""
    from metrics.passage_utils import ALPHA_WORD_RE

    all_a = [w.lower() for w in ALPHA_WORD_RE.findall(txt or "") if len(w) >= 2]
    if len(all_a) < 40:
        return None
    head = all_a[:n_toks]
    spec_u = {w for w in head if len(w) >= 4 and w not in GENERIC_ML_WORDS}
    return round(len(spec_u) / len(head), 4)
