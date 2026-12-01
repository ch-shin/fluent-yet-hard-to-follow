"""Passage extraction, scientific sentence segmentation, and traditional readability baselines."""
import re
from dataclasses import dataclass

WORD_RE = re.compile(r"[A-Za-z0-9]+(?:['’-][A-Za-z0-9]+)*")
ALPHA_WORD_RE = re.compile(r"[A-Za-z]+")
VOWEL_GROUP_RE = re.compile(r"[aeiouy]+", re.I)

INTRO_RE = re.compile(r"^\s*(?:1\.?\s+)?introduction\s*$", re.I)
SEC2_RE = re.compile(r"^\s*(?:2\.?\s+(?:related|background|preliminar|method|problem|setup|approach|framework|model)|related work|background|preliminaries)\b", re.I)
ANY_SEC_RE = re.compile(r"^\s*(?:[2-9]\.?\s+[A-Z][A-Za-z0-9\s-]{2,50}|(?:related work|background|preliminaries|method|methodology|approach|experiments?|discussion|conclusion)s?)\s*$", re.I)

# Common scientific abbreviations that should not trigger sentence splits.
ABBREV_RE = re.compile(
    r"\b(?:e\.g|i\.e|et al|cf|vs|fig|figs|eq|eqs|sec|secs|tab|tabs|alg|thm|prop|lem|cor|def|app|no|nos|dr|prof|mr|ms|vol|pp|st|etc|approx|resp)\.$",
    re.I,
)

DISCOURSE_MARKERS = re.compile(
    r"\b(?:therefore|thus|hence|consequently|accordingly|furthermore|moreover|however|nevertheless|nonetheless|"
    r"conversely|meanwhile|instead|specifically|notably|importantly|additionally|similarly|likewise|in contrast|"
    r"in particular|as a result|for example|for instance|because|since|although|whereas)\b",
    re.I,
)


@dataclass
class Sentence:
    sent_id: int
    para_id: int
    text: str


def extract_intro_passage(full_text: str, min_words: int = 180, target_words: int = 380, max_words: int = 500) -> str:
    """Extract a clean Introduction passage (complete paragraphs) from extracted main-body text.

    Falls back to the opening body paragraphs after the Abstract if no explicit Introduction heading is found.
    """
    raw_lines = [ln.strip() for ln in (full_text or "").splitlines()]
    # Find Introduction heading
    intro_idx = next((i for i, ln in enumerate(raw_lines) if INTRO_RE.match(ln)), None)
    if intro_idx is not None:
        start = intro_idx + 1
        end = next((i for i in range(start + 1, len(raw_lines)) if SEC2_RE.match(raw_lines[i]) or ANY_SEC_RE.match(raw_lines[i])), len(raw_lines))
        section_lines = raw_lines[start:end]
    else:
        # Skip leading title/abstract heading if present
        start = 0
        for i, ln in enumerate(raw_lines[:20]):
            if re.match(r"^\s*abstract\s*$", ln, re.I):
                start = i + 1
                break
        section_lines = raw_lines[start:]

    # Group into paragraphs. Some extracted texts have blank lines between paragraphs; others are line-wrapped.
    paragraphs = _reconstruct_paragraphs(section_lines)
    chosen, total = [], 0
    for p in paragraphs:
        w = len(WORD_RE.findall(p))
        if w < 15:
            continue
        if chosen and total + w > max_words:
            break
        chosen.append(p)
        total += w
        if total >= target_words:
            break

    # If a single giant paragraph exceeded max_words, trim cleanly at sentence boundaries.
    if not chosen and paragraphs:
        sents = split_sentences(paragraphs[0])
        acc, acc_w = [], 0
        for s in sents:
            sw = len(WORD_RE.findall(s.text))
            if acc and acc_w + sw > max_words:
                break
            acc.append(s.text)
            acc_w += sw
        if acc:
            chosen = [" ".join(acc)]
            total = acc_w

    if total < min_words:
        # Extend beyond section boundary if intro was very short
        all_paras = _reconstruct_paragraphs(raw_lines[1:])
        chosen, total = [], 0
        for p in all_paras:
            w = len(WORD_RE.findall(p))
            if w < 15:
                continue
            if chosen and total + w > max_words:
                break
            chosen.append(p)
            total += w
            if total >= target_words:
                break

    return "\n\n".join(chosen).strip()


def _reconstruct_paragraphs(lines: list[str]) -> list[str]:
    """Merge wrapped lines into clean paragraphs while preserving paragraph breaks."""
    non_empty = [ln for ln in lines if ln]
    if not non_empty:
        return []
    has_blank_breaks = any(ln == "" for ln in lines[1:-1])
    paras = []
    buf = []
    for ln in lines:
        if not ln:
            if buf:
                paras.append(_join_lines(buf))
                buf = []
            continue
        # Drop stray section headings or figure/table caption lines inside passage
        if re.match(r"^(?:figure|fig\.|table|algorithm)\s+\d+[:.]", ln, re.I):
            if buf:
                paras.append(_join_lines(buf))
                buf = []
            continue
        if re.match(r"^\d+(?:\.\d+)*\s+[A-Z]", ln) and len(ln.split()) <= 10:
            if buf:
                paras.append(_join_lines(buf))
                buf = []
            continue
        buf.append(ln)
        # If text has no blank lines at all, treat lines > 180 chars as standalone paragraphs (common in clean parquet)
        if not has_blank_breaks and len(ln) > 180 and ln[-1] in ".?!":
            paras.append(_join_lines(buf))
            buf = []
    if buf:
        paras.append(_join_lines(buf))
    return [p for p in paras if len(WORD_RE.findall(p)) >= 10]


def _join_lines(buf: list[str]) -> str:
    txt = " ".join(buf)
    txt = re.sub(r"\s+", " ", txt).strip()
    return txt


def split_sentences(passage: str) -> list[Sentence]:
    """Segment a passage into scientific sentences, preserving paragraph indices."""
    raw_paras = [p.strip() for p in re.split(r"\n\s*\n+", (passage or "").strip()) if p.strip()]
    sentences = []
    sid = 1
    for pid, para in enumerate(raw_paras, 1):
        # Clean inline whitespace
        para = re.sub(r"\s+", " ", para).strip()
        # Split on sentence-ending punctuation followed by whitespace and uppercase/digit/quote/bracket
        tokens = re.split(r'(?<=[.?!])\s+(?=[A-Z0-9(\["\x27“])', para)
        merged = []
        for tok in tokens:
            if merged and (ABBREV_RE.search(merged[-1]) or re.search(r"\b[A-Z]\.$", merged[-1])):
                merged[-1] = merged[-1] + " " + tok
            else:
                merged.append(tok)
        for s in merged:
            s = s.strip()
            if len(WORD_RE.findall(s)) >= 3:
                sentences.append(Sentence(sent_id=sid, para_id=pid, text=s))
                sid += 1
    return sentences


def format_numbered_passage(sentences: list[Sentence]) -> str:
    """Render numbered sentences with explicit [PARAGRAPH k] markers for LLM prompts."""
    out = []
    cur_p = None
    for s in sentences:
        if s.para_id != cur_p:
            if cur_p is not None:
                out.append("")
            out.append(f"[PARAGRAPH {s.para_id}]")
            cur_p = s.para_id
        out.append(f"[S{s.sent_id}] {s.text}")
    return "\n".join(out)


def _count_syllables(word: str) -> int:
    w = word.lower()
    if len(w) <= 3:
        return 1
    w = re.sub(r"(?:es|ed|e)$", "", w)
    groups = VOWEL_GROUP_RE.findall(w)
    return max(1, len(groups))


def compute_baselines(passage: str, sentences: list[Sentence] | None = None) -> dict:
    """Traditional readability and surface cohesion baselines (zero LLM calls)."""
    if sentences is None:
        sentences = split_sentences(passage)
    words = WORD_RE.findall(passage)
    alpha_words = ALPHA_WORD_RE.findall(passage)
    n_words = len(words)
    n_sents = max(len(sentences), 1)
    n_alpha = max(len(alpha_words), 1)
    syllables = sum(_count_syllables(w) for w in alpha_words)

    asl = n_words / n_sents
    asw = syllables / n_alpha
    fk_grade = 0.39 * asl + 11.8 * asw - 15.59
    flesch_ease = 206.835 - 1.015 * asl - 84.6 * asw
    ttr = len({w.lower() for w in alpha_words}) / n_alpha

    # Surface adjacent-sentence lexical overlap (content-word Jaccard)
    stop = {"the", "a", "an", "of", "to", "in", "and", "or", "for", "on", "with", "that", "this", "is", "are", "be", "by", "as", "we", "our", "it", "from", "at", "which", "can", "also", "have", "has", "not", "their", "these", "such"}
    sent_sets = [
        {w.lower() for w in ALPHA_WORD_RE.findall(s.text) if len(w) > 2 and w.lower() not in stop}
        for s in sentences
    ]
    overlaps = []
    for a, b in zip(sent_sets, sent_sets[1:]):
        union = a | b
        overlaps.append(len(a & b) / len(union) if union else 0.0)
    adj_overlap = sum(overlaps) / len(overlaps) if overlaps else 0.0

    # Discourse marker rate per adjacent transition
    marker_hits = sum(1 for s in sentences[1:] if DISCOURSE_MARKERS.search(s.text))
    n_trans = max(len(sentences) - 1, 1)

    return {
        "word_count": n_words,
        "n_sentences": len(sentences),
        "mean_sent_len": round(asl, 2),
        "flesch_kincaid_grade": round(fk_grade, 2),
        "flesch_reading_ease": round(flesch_ease, 2),
        "type_token_ratio": round(ttr, 3),
        "adj_lexical_overlap": round(adj_overlap, 3),
        "discourse_marker_rate": round(marker_hits / n_trans, 3),
    }
