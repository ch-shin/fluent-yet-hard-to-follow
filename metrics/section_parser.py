"""Unified section parser (Abstract, Intro, Related Work, Method, Theory, Experiments)
and deterministic cognitive-burden baselines (undefined acronym rate, lexical overlap, FK grade).

Handles both:
  - `woog` omissions/ plain-text ICLR papers (ALL-CAPS / numbered headings, figures/tables stripped)
  - `SciSlopBench` body_txt papers (unmarked opening abstract + Markdown `## Heading` sections)
"""
import re

from metrics.passage_utils import (
    ALPHA_WORD_RE,
    Sentence,
    WORD_RE,
    compute_baselines,
    split_sentences,
)

# Back-matter headings where main paper text ends
BACKMATTER_LINE_RE = re.compile(
    r"^\s*(?:#+\s*)?(?:[A-Z]?\d*\.?\d*\s+)?(?:"
    r"references|bibliography|acknowledge?ments?|appendix|appendices|supplementary materials?|"
    r"ethics statement|reproducibility statement|broader impact|impact statement|"
    r"(?:ai|llm|large language models?|generative ai) (?:use |usage )?(?:statement|disclosure|declaration)|"
    r"(?:the )?(?:use|usage) of (?:large language models?|llms?|ai)"
    r")(?:\s*\(llms?\))?\s*$",
    re.I,
)

# Canonical section classifiers (matched on cleaned heading title)
SECTION_PATTERNS = [
    ("abstract", re.compile(r"^abstract$", re.I)),
    ("introduction", re.compile(r"^introduction$", re.I)),
    ("related_work", re.compile(r"^(?:related works?|background(?: and related work)?|prior work|literature review)$", re.I)),
    ("theory", re.compile(r"(?:\btheory\b|\btheoretical\b|\bconvergence\b|\bgeneralization bounds?\b|\bsample complexity\b|\bguarantees?\b|\bmathematical analysis\b|\bidentifiability\b|\bprovable\b)", re.I)),
    ("experiments", re.compile(r"(?:\bexperiments?\b|\bexperimental\b|\bempirical\b|\bevaluation\b|\bresults\b|\bbenchmarks?\b|\bablation)", re.I)),
    ("conclusion", re.compile(r"^(?:conclusions?|discussion(?: and conclusion)?|concluding remarks|limitations|summary)$", re.I)),
    ("method", re.compile(r"(?:method|methodology|approach|framework|algorithm|model|architecture|formulation|preliminar|problem (?:setup|statement|formulation)|proposed|system|design|training|inference|learning)", re.I)),
]

# Universal ML/general acronyms & ALL-CAPS English/math tokens that should NOT count as undefined paper jargon
COMMON_ACRONYMS = {
    # Universal ML/AI/CS fields & classic/modern staple models/datasets across 2018-2027
    "AI", "ML", "DL", "NLP", "CV", "RL", "DRL", "LLM", "LLMS", "VLM", "VLMS", "MLLM", "VL", "AGI",
    "GPU", "GPUS", "CPU", "CPUS", "TPU", "TPUS", "RAM", "API", "APIS", "URL", "PDF", "JSON", "HTML", "HTTP", "SQL", "CSV", "CUDA", "NVIDIA",
    "CNN", "CNNS", "RNN", "RNNS", "MLP", "MLPS", "GAN", "GANS", "VAE", "VAES", "GNN", "GNNS", "GCN", "DNN", "DNNS", "NN", "NNS",
    "LSTM", "LSTMS", "GRU", "GRUS", "BERT", "GPT", "CLIP", "VGG", "VIT", "DDPM", "FFN", "KV", "RAG", "COT", "SFT", "RLHF", "DPO", "LORA", "SSL",
    "DQN", "PPO", "MDP", "MDPS", "TD", "MNIST", "CIFAR", "SVHN", "COCO", "GLUE", "MMLU", "GSM",
    "CLS", "UNK", "EOS", "BOS", "PAD", "SEP", "MASK", "BPE", "OOV",
    "SGD", "KL", "MSE", "MAE", "RMSE", "AUC", "ROC", "AUROC", "AUPRC", "FPR", "TPR", "FNR", "ACC", "BLEU", "ROUGE", "MMD", "ELBO", "NLL", "PPL", "ECE", "FID", "PSNR", "SSIM", "SOTA", "IOU", "AP", "CE",
    "SVM", "SVMS", "KNN", "PCA", "SVD", "MAP", "MLE", "EM", "MCMC", "ODE", "PDE", "SDE", "PSD", "SPD", "QR", "FFT", "NP", "PAC", "BN", "LN", "RELU", "GELU", "ADAM", "ADAMW", "FC", "RHS", "LHS", "IID", "OOD",
    "ICLR", "ICML", "ACL", "EMNLP", "CVPR", "ICCV", "ECCV", "AAAI", "IEEE", "ACM", "MIT", "USA", "US", "UK", "EU", "ARXIV", "UCI", "ILSVRC", "PASCAL", "IBM", "UC", "CA", "NY", "MA", "TX", "WA", "PA", "NJ",
    "QA", "MT", "ASR", "TTS", "OCR", "RGB", "FPS", "FLOP", "FLOPS", "VRAM", "BF16", "FP16", "FP32", "INT8", "MB", "GB", "TB", "MS", "HZ", "DB", "GTX", "RTX", "V100", "A100", "H100",
    "II", "III", "IV", "VI", "VII", "VIII", "IX", "XI", "XII", "EQ", "FIG", "TAB", "SEC", "APP", "ALG", "THM", "DEF", "PROP",
    "NO", "ID", "IDS", "VS", "EG", "IE", "ET", "AL", "SD", "SE", "CI", "STD", "VAR", "AVG", "MIN", "MAX", "SUM", "LOG", "EXP", "ARG", "INF", "SUP", "DIM", "DET",
    # Common ALL-CAPS English / section-header words (never acronyms)
    "OF", "AND", "THE", "FOR", "WITH", "IN", "ON", "TO", "BY", "AS", "OR", "AN", "IS", "BE", "AT", "IT", "WE", "OUR", "FROM", "THAT", "THIS", "ARE", "WAS", "NOT", "CAN", "ALL", "NEW", "OLD", "ONE", "TWO", "USE",
    "WORK", "METHOD", "MODEL", "MODELS", "SETUP", "ETHICS", "NEURAL", "DEEP", "DATA", "TEST", "TRAIN", "TABLE", "FIGURE", "PROOF", "LEMMA", "NOTE", "PART", "STEP", "CASE", "TIME", "SIZE", "RATE", "LOSS", "TRUE", "FALSE", "NONE", "NULL", "BOTH", "EACH", "MAIN", "FULL", "HIGH", "LOW", "BASE", "TASK", "TASKS", "TEXT", "CODE", "EVAL", "NORM", "REAL", "ZERO", "SIGN", "RANK", "GRAD", "PAPER", "STUDY", "ERROR", "SCORE", "LAYER", "INPUT", "STATE", "GRAPH", "IMAGE", "TOKEN", "VIDEO", "AUDIO", "AGENT", "VALUE", "PRIOR", "BOUND", "NOISE", "SCALE", "SHIFT", "DRIFT", "FLOW", "COST", "RISK", "TERM", "TERMS", "RULE", "RULES", "PAIR", "PAIRS", "LIST", "TREE", "NODE", "NODES", "EDGE", "EDGES", "PATH", "PATHS", "HEAD", "HEADS", "MASK", "SOFT", "HARD", "FAST", "SLOW", "NEXT", "LAST", "FIRST", "FINAL", "LOCAL", "EXACT", "UPPER", "LOWER", "INNER", "OUTER", "CROSS", "MULTI", "INTER", "INTRA", "HYPER", "META", "SEMI", "SELF", "AUTO", "OPEN", "FREE", "PURE", "RAW",
}
ACRONYM_RE = re.compile(r"\b([A-Z]{2,6})\b")


PLACEHOLDER_TAG_RE = re.compile(r"\[(?:CITE|MATH|REF|FIG|FIGURE|TAB|TABLE|EQ|EQUATION|OMITTED[^\]]*)\]", re.I)


def strip_backmatter_and_headers(raw_text: str, *, strip_placeholders: bool = True) -> str:
    """Truncate text at References/Appendix/Ethics/LLM-Disclosure, drop ALL-CAPS headings, and strip parser placeholder tags."""
    out_lines = []
    for ln in (raw_text or "").splitlines():
        s = ln.strip()
        if not s:
            continue
        if BACKMATTER_LINE_RE.match(s):
            break
        # Drop short ALL-CAPS section/subsection header lines (e.g. "2 RELATED WORK", "3.1 EXPERIMENTAL SETUP")
        letters = [ch for ch in s if ch.isalpha()]
        if len(s) <= 95 and letters and (sum(ch.isupper() for ch in letters) / len(letters)) >= 0.80:
            continue
        out_lines.append(PLACEHOLDER_TAG_RE.sub(" ", ln) if strip_placeholders else ln)
    return "\n".join(out_lines)


def _clean_heading(line: str) -> tuple[bool, str, int]:
    """Detect whether a line is a section heading. Returns (is_heading, clean_title, level)."""
    s = line.strip()
    if not s or len(s) > 95:
        return False, "", 0
    # Markdown heading (SciSlopBench body_txt)
    m = re.match(r"^(#{1,4})\s+(.+?)\s*$", s)
    if m:
        lvl = len(m.group(1))
        title = re.sub(r"^(?:\d+(?:\.\d+)*\.?\s+)", "", m.group(2)).strip(" .:-")
        return True, title, lvl
    # Numbered plain-text heading: "1 INTRODUCTION", "3. Method", "4.1 Theoretical Analysis"
    m = re.match(r"^(\d+(?:\.\d+)*)\.?\s+([A-Z][A-Za-z0-9\s:&/,-]{2,75})$", s)
    if m and not s.endswith(".") and len(m.group(2).split()) <= 11:
        num = m.group(1)
        lvl = 1 if "." not in num else 2
        return True, m.group(2).strip(" .:-"), lvl
    # Unnumbered ALL-CAPS heading common in woog omissions/clean ("ABSTRACT", "INTRODUCTION", "RELATED WORK", "METHOD")
    if s.isupper() and 4 <= len(s) <= 65 and len(s.split()) <= 9 and re.match(r"^[A-Z][A-Z0-9\s:&/,-]+$", s):
        # Avoid matching paper title lines (handled by checking canonical / non-title heuristics later)
        if not s.endswith(".") and not re.search(r"\d{3,}", s):
            return True, s.strip(" .:-"), 1
    return False, "", 0


def _classify_heading(title: str) -> str | None:
    t = re.sub(r"\s+", " ", title).strip()
    for canon, pat in SECTION_PATTERNS:
        if pat.search(t):
            return canon
    return None


def _is_clean_prose_sentence(text: str) -> bool:
    """Reject PDF figure-label dumps, bare tables, and non-sentential fragments."""
    words = WORD_RE.findall(text)
    if len(words) < 6:
        return False
    alpha = ALPHA_WORD_RE.findall(text)
    if len(alpha) < 5:
        return False
    # Reject lines that are mostly numbers/symbols (tables/axes)
    if len(alpha) / max(len(words), 1) < 0.55:
        return False
    # Reject lines with almost no lowercase letters (ALL-CAPS figure labels / headings)
    lower_chars = sum(1 for c in text if c.islower())
    upper_chars = sum(1 for c in text if c.isupper())
    if lower_chars < 15 or (upper_chars > lower_chars * 1.2):
        return False
    # Must contain at least one common English function word or verb-like lowercase word
    if not re.search(r"\b(?:the|a|an|of|to|in|is|are|was|were|we|our|this|that|for|with|by|on|as|be|can|from)\b", text, re.I):
        return False
    return True


def _clean_section_text(
    lines: list[str], min_words: int, target_words: int, max_words: int, *, strip_placeholders: bool,
) -> str:
    """Reconstruct clean paragraphs from section lines and trim cleanly to a target length window."""
    # Group lines into paragraphs
    has_blanks = any(ln.strip() == "" for ln in lines[1:-1])
    paras, buf = [], []
    for raw in lines:
        ln = raw.strip()
        if not ln:
            if buf:
                paras.append(" ".join(buf))
                buf = []
            continue
        if re.match(r"^(?:figure|fig\.|table|algorithm)\s+\d+[:.]", ln, re.I):
            if buf:
                paras.append(" ".join(buf))
                buf = []
            continue
        # Drop pure numeric lines or short stray label lines
        if re.match(r"^[\d\s.,%+-]+$", ln):
            continue
        buf.append(ln)
        if not has_blanks and len(ln) > 180 and ln[-1] in ".?!":
            paras.append(" ".join(buf))
            buf = []
    if buf:
        paras.append(" ".join(buf))

    # Filter out non-prose figure/table sentences inside each paragraph
    clean_paras = []
    for p in paras:
        if strip_placeholders:
            p = PLACEHOLDER_TAG_RE.sub(" ", p)
        p = re.sub(r"(\w)-\s+(\w)", r"\1\2", p)
        p = re.sub(r"\s+", " ", p).strip()
        sents = [s.text for s in split_sentences(p) if _is_clean_prose_sentence(s.text)]
        if sents:
            clean_paras.append(" ".join(sents))

    # Accumulate complete paragraphs up to target/max words
    chosen, total = [], 0
    for p in clean_paras:
        w = len(WORD_RE.findall(p))
        if w < 12:
            continue
        if chosen and total + w > max_words:
            break
        chosen.append(p)
        total += w
        if total >= target_words:
            break

    # If first paragraph alone exceeded max_words, trim at sentence boundary
    if not chosen and clean_paras:
        acc, acc_w = [], 0
        for s in split_sentences(clean_paras[0]):
            sw = len(WORD_RE.findall(s.text))
            if acc and acc_w + sw > max_words:
                break
            acc.append(s.text)
            acc_w += sw
        if acc:
            chosen = [" ".join(acc)]
            total = acc_w

    if total < min_words:
        return ""
    return (chr(10) + chr(10)).join(chosen).strip()


def parse_paper_sections(
    full_text: str, *, is_scislop: bool = False, strip_placeholders: bool = True,
) -> dict[str, str]:
    """Parse a paper into canonical sections: abstract, introduction, related_work, method, theory, experiments.

    Strictly separates Abstract from Introduction (zero bleed).
    """
    raw_lines = (full_text or "").splitlines()
    # Truncate at first back-matter heading (after line 20 so early words don't trigger)
    end_idx = len(raw_lines)
    for i in range(20, len(raw_lines)):
        if BACKMATTER_LINE_RE.match(raw_lines[i].strip()):
            end_idx = i
            break
    lines = raw_lines[:end_idx]

    # Collect top-level section spans
    sections: list[tuple[str, str, list[str]]] = []  # (canon_or_raw, title, body_lines)
    cur_canon = "abstract" if is_scislop else "preamble"
    cur_title = "Abstract" if is_scislop else "Preamble"
    cur_buf: list[str] = []
    seen_intro = False

    for i, ln in enumerate(lines):
        is_h, title, lvl = _clean_heading(ln)
        if is_h:
            canon = _classify_heading(title)
            # In plain-text woog papers, ALL-CAPS lines before ABSTRACT are the paper title — ignore until ABSTRACT/INTRO
            if not is_scislop and cur_canon == "preamble" and canon not in ("abstract", "introduction"):
                cur_buf.append(ln)
                continue
            # Top-level section break: either known canonical section, or lvl == 1 after intro
            if canon is not None or (lvl == 1 and seen_intro):
                if cur_buf:
                    sections.append((cur_canon, cur_title, cur_buf))
                if canon == "introduction":
                    seen_intro = True
                # If an unrecognized top-level heading sits between Intro/Related and Experiments, it's usually the paper's named Method section!
                if canon is None:
                    canon = "method_candidate"
                cur_canon = canon
                cur_title = title
                cur_buf = []
                continue
            # Subheading (lvl >= 2) inside an active section: if it explicitly signals theory, split; otherwise stay in parent section
            if canon == "theory":
                if cur_buf:
                    sections.append((cur_canon, cur_title, cur_buf))
                cur_canon = "theory"
                cur_title = title
                cur_buf = []
                continue
        cur_buf.append(ln)
    if cur_buf:
        sections.append((cur_canon, cur_title, cur_buf))

    # Merge chunks per canonical section; promote `method_candidate` sections appearing before `experiments` to `method`
    grouped: dict[str, list[str]] = {}
    seen_exp = False
    for canon, _title, buf in sections:
        if canon == "experiments":
            seen_exp = True
        target = canon
        if canon == "method_candidate":
            target = "method" if not seen_exp else "other"
        if target in ("abstract", "introduction", "related_work", "method", "theory", "experiments", "conclusion"):
            grouped.setdefault(target, []).extend(buf + [""])

    # Extract cleanly sized prose passages per section
    windows = {
        "abstract": (80, 220, 350),
        "introduction": (150, 360, 480),
        "related_work": (120, 320, 460),
        "method": (180, 450, 620),
        "theory": (120, 360, 520),
        "experiments": (150, 360, 480),
        "conclusion": (70, 220, 360),
    }
    out = {}
    for sec, (mn, tg, mx) in windows.items():
        if sec in grouped:
            cleaned = _clean_section_text(grouped[sec], mn, tg, mx, strip_placeholders=strip_placeholders)
            if cleaned:
                out[sec] = cleaned
    return out


def compute_undefined_acronym_rate(passage: str, prior_context: str = "") -> dict:
    """Deterministic PGS companion: fraction of non-trivial acronyms used without prior parenthetical expansion."""
    full_prior = (prior_context or "")
    matches = list(ACRONYM_RE.finditer(passage))
    seen = set()
    n_total, n_undef = 0, 0
    undef_list = []
    for m in matches:
        acr = m.group(1)
        if acr in seen or acr in COMMON_ACRONYMS:
            continue
        seen.add(acr)
        n_total += 1
        # Check if defined via "(ACR)" anywhere before or right at first occurrence (incl. prior_context)
        prefix = full_prior + " " + passage[: m.end() + 2]
        def_pat = re.compile(rf"\(\s*{re.escape(acr)}\s*\)|\b{re.escape(acr)}\s*\([A-Za-z][^)]{{3,60}}\)")
        if not def_pat.search(prefix):
            n_undef += 1
            undef_list.append(acr)
    return {
        "n_acronyms": n_total,
        "n_undef_acronyms": n_undef,
        "undef_acronym_rate": round(n_undef / n_total, 4) if n_total else None,
        "undef_acronyms": undef_list[:8],
    }


def compute_all_deterministic(passage: str, sentences: list[Sentence] | None = None, prior_context: str = "") -> dict:
    base = compute_baselines(passage, sentences)
    acr = compute_undefined_acronym_rate(passage, prior_context=prior_context)
    return {
        **base,
        "n_acronyms": acr["n_acronyms"],
        "n_undef_acronyms": acr["n_undef_acronyms"],
        "undef_acronym_rate": acr["undef_acronym_rate"],
    }


# --- Additional deterministic signals for the 3 Universal WS indices ---

DEF_CUE_RE = re.compile(
    r"\b(?:defined\s+as|define[sd]?|denotes?|denoted\s+by|refers?\s+to|known\s+as|called|"
    r"termed|namely|i\.e\.|which\s+(?:is|are|measures?|computes?|represents?|captures?)|"
    r"where\s+[A-Za-z\\]|introduc(?:e|ing|ed)\s+(?:the|a))\b",
    re.I,
)
# Specialized technical compounds / CamelCase / LaTeX symbols
COMPOUND_TERM_RE = re.compile(
    r"\b(?:[A-Z][a-z]+[A-Z][A-Za-z0-9]*|[A-Za-z]{2,}-[A-Za-z]{2,}(?:-[A-Za-z]{2,})?)\b"
)
MATH_SYM_RE = re.compile(r"\\(?:mathcal|mathbb|mathbf|boldsymbol)?\{?[A-Za-z]{2,12}\}?|\b[A-Za-z]_[A-Za-z0-9{]+")
GENERIC_HYPHEN = {
    "state-of-the-art", "real-world", "end-to-end", "large-scale", "fine-tuning", "fine-tuned",
    "pre-trained", "pre-training", "zero-shot", "few-shot", "one-shot", "multi-task", "cross-entropy",
    "high-dimensional", "low-dimensional", "well-known", "long-range", "short-term", "long-term",
    "open-source", "self-supervised", "semi-supervised", "non-linear", "sub-optimal", "trade-off",
    "trade-offs", "follow-up", "built-in", "up-to-date", "step-by-step", "in-distribution", "out-of-distribution",
    "first-order", "second-order", "mini-batch", "time-series", "two-stage", "multi-step", "multi-modal",
}


def compute_premature_term_rate(passage: str, sentences: list[Sentence] | None = None, prior_context: str = "") -> dict:
    """Deterministic Index-1 signal: fraction of paper-specific technical compounds/symbols used before any local/prior definitional cue."""
    if sentences is None:
        sentences = split_sentences(passage)
    prior_lower = (prior_context or "").lower()
    seen = set()
    n_terms, n_premature = 0, 0
    seen_text_so_far = prior_lower
    for s in sentences:
        txt = s.text
        cands = []
        for m in COMPOUND_TERM_RE.finditer(txt):
            tok = m.group(0)
            if tok.lower() in GENERIC_HYPHEN or len(tok) < 4:
                continue
            cands.append(tok)
        for m in MATH_SYM_RE.finditer(txt):
            cands.append(m.group(0))
        has_def_cue_in_sent = bool(DEF_CUE_RE.search(txt)) or bool(re.search(r"\([A-Za-z0-9\s-]{3,40}\)", txt))
        for tok in cands:
            key = tok.lower()
            if key in seen:
                continue
            seen.add(key)
            n_terms += 1
            defined_prior = key in seen_text_so_far
            if not defined_prior and not has_def_cue_in_sent:
                n_premature += 1
        seen_text_so_far += " " + txt.lower()
    return {
        "n_tech_terms": n_terms,
        "n_premature_terms": n_premature,
        "premature_term_rate": round(n_premature / n_terms, 4) if n_terms else None,
    }


def compute_semantic_drift(passage: str, sentences: list[Sentence] | None = None) -> dict:
    """Deterministic Index-3 signal: mean consecutive-sentence TF-IDF (word + char 4-gram) cosine distance."""
    import math
    from collections import Counter

    if sentences is None:
        sentences = split_sentences(passage)
    if len(sentences) < 2:
        return {"semantic_drift": None}

    stop = {"the", "a", "an", "of", "to", "in", "and", "or", "for", "on", "with", "that", "this", "is", "are", "be", "by", "as", "we", "our", "it", "from", "at", "which", "can", "also", "have", "has", "not", "their", "these", "such"}

    def featurize(text: str) -> Counter:
        toks = [w.lower() for w in ALPHA_WORD_RE.findall(text) if len(w) > 2 and w.lower() not in stop]
        c = Counter(toks)
        for w in toks:
            if len(w) >= 4:
                for i in range(len(w) - 3):
                    c["#" + w[i:i+4]] += 0.5
        return c

    vecs = [featurize(s.text) for s in sentences]
    df = Counter()
    for v in vecs:
        for k in v:
            df[k] += 1
    n_docs = len(vecs)
    idf = {k: math.log((1 + n_docs) / (1 + cnt)) + 1.0 for k, cnt in df.items()}

    tfidf = [{k: tf * idf[k] for k, tf in v.items()} for v in vecs]
    norms = [math.sqrt(sum(val * val for val in v.values())) for v in tfidf]

    dists = []
    for i in range(len(tfidf) - 1):
        na, nb = norms[i], norms[i + 1]
        if na == 0 or nb == 0:
            dists.append(1.0)
            continue
        a, b = tfidf[i], tfidf[i + 1]
        if len(a) > len(b):
            a, b = b, a
        dot = sum(val * b.get(k, 0.0) for k, val in a.items())
        cos = max(0.0, min(1.0, dot / (na * nb)))
        dists.append(1.0 - cos)
    return {"semantic_drift": round(sum(dists) / len(dists), 4)}


def compute_mattr(text: str, window: int = 50) -> float | None:
    """Length-invariant Moving-Average Type-Token Ratio (pure local synonym cycling for Index 3)."""
    from collections import Counter

    toks = [w.lower() for w in ALPHA_WORD_RE.findall(text or "") if len(w) > 2]
    if len(toks) < 20:
        return None
    if len(toks) <= window:
        return round(len(set(toks)) / len(toks), 4)
    counts = Counter(toks[:window])
    uniq = len(counts)
    acc = uniq / window
    n_win = 1
    for i in range(window, len(toks)):
        old_w = toks[i - window]
        counts[old_w] -= 1
        if counts[old_w] == 0:
            del counts[old_w]
            uniq -= 1
        new_w = toks[i]
        if new_w not in counts:
            uniq += 1
        counts[new_w] += 1
        acc += uniq / window
        n_win += 1
    return round(acc / n_win, 4)
