"""Extract main-body text (Abstract .. first back-matter heading) for every paper.

Supports two sources (--source auto|hf|pdf):
  hf   reads symmetrically cleaned full text from data/raw/hf/{dr2027,human}_clean.parquet
       (`woog/open-text-detector-papers`, `positioned-clean-v2`)
  pdf  extracts directly from local PDFs under data/<group>/pdf/ via PyMuPDF

Removed: running headers/footers, page numbers, margin line numbers, title/author block, and everything from the
first References / Bibliography / Acknowledgments / Appendix / Ethics / Reproducibility / LLM-usage heading on.
Outputs data/<group>/text/<forum_id>.txt and data/raw/extraction.csv (word counts and failure reasons).
"""
import argparse
import csv
import re
import sys
from collections import Counter
from multiprocessing import Pool

import pyarrow.parquet as pq
import pymupdf

from common import BACKMATTER_RE, GROUPS, RAW, count_words

MIN_WORDS = 1000
HEADER_RE = re.compile(r"^(under review as a conference paper at iclr|published as a conference paper at iclr)", re.I)
NUMERIC_RE = re.compile(r"^[\d\s.,]+$")
ABSTRACT_RE = re.compile(r"^\s*a\s?bstract\s*[.:—-]?\s*$", re.I)
SMALLCAPS_RE = re.compile(r"\b([A-Z])\s+([A-Z]{2,})\b")
HF_FILES = {
    "iclr2027_desk_rejected_llm": RAW / "hf" / "dr2027_clean.parquet",
    "human_era_pre2023": RAW / "hf" / "human_clean.parquet",
}


def norm_line(text: str) -> str:
    return SMALLCAPS_RE.sub(r"\1\2", text).strip()


def page_lines(page):
    """Lines of a page in reading order, dropping margin line numbers and numeric-only lines."""
    w = page.rect.width
    out = []
    for b in page.get_text("dict", sort=True)["blocks"]:
        for line in b.get("lines", []):
            text = "".join(s["text"] for s in line["spans"]).strip()
            x0, _, x1, _ = line["bbox"]
            if not text or NUMERIC_RE.match(text):
                continue
            if (x1 < 0.12 * w or x0 > 0.88 * w) and len(text) < 8:
                continue
            if HEADER_RE.match(text):
                continue
            out.append(text)
    return out


def extract_from_lines(lines):
    if sum(len(ln) for ln in lines) < 500:
        return None, {"status": "no_text_layer"}
    start = next((i for i, ln in enumerate(lines) if ABSTRACT_RE.match(norm_line(ln))), None)
    begin = start if start is not None else 0
    end = next((i for i in range(begin + 1, len(lines)) if BACKMATTER_RE.match(norm_line(lines[i]))), None)
    body = lines[begin:end]
    text = "\n".join(body)
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)  # rejoin hyphenated line breaks
    info = {
        "abstract_found": int(start is not None),
        "backmatter_heading": lines[end].strip() if end is not None else "",
        "status": "ok",
    }
    if end is None:
        info["status"] = "no_backmatter_heading"
    elif count_words(text) < MIN_WORDS:
        info["status"] = "too_short"
    return text, info


def work_pdf(args):
    group, pdf_path = args
    fid = pdf_path.stem
    try:
        with pymupdf.open(pdf_path) as doc:
            lines = [ln for page in doc for ln in page_lines(page)]
        text, info = extract_from_lines(lines)
    except Exception as e:
        text, info = None, {"status": f"error: {str(e)[:150]}"}
    row = {"group": group, "forum_id": fid, "source": "pdf", "word_count": "", "abstract_found": "", "backmatter_heading": "", **info}
    if text is not None:
        row["word_count"] = count_words(text)
        (GROUPS[group] / "text" / f"{fid}.txt").write_text(text)
    return row


def work_hf(args):
    group, fid, raw_text = args
    try:
        lines = [ln.strip() for ln in (raw_text or "").splitlines()
                 if ln.strip() and not NUMERIC_RE.match(ln.strip()) and not HEADER_RE.match(ln.strip())]
        text, info = extract_from_lines(lines)
    except Exception as e:
        text, info = None, {"status": f"error: {str(e)[:150]}"}
    row = {"group": group, "forum_id": fid, "source": "hf_clean", "word_count": "", "abstract_found": "", "backmatter_heading": "", **info}
    if text is not None:
        row["word_count"] = count_words(text)
        (GROUPS[group] / "text" / f"{fid}.txt").write_text(text)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["auto", "hf", "pdf"], default="auto")
    args = ap.parse_args()

    use_hf = args.source == "hf" or (args.source == "auto" and all(p.exists() for p in HF_FILES.values()))
    jobs = []
    for group, d in GROUPS.items():
        (d / "text").mkdir(parents=True, exist_ok=True)
        if use_hf:
            tbl = pq.read_table(HF_FILES[group], columns=["openreview_id", "text"])
            for fid, txt in zip(tbl["openreview_id"].to_pylist(), tbl["text"].to_pylist()):
                jobs.append((group, fid, txt))
        else:
            jobs += [(group, p) for p in sorted((d / "pdf").glob("*.pdf"))]

    worker = work_hf if use_hf else work_pdf
    with Pool(16) as pool:
        rows = pool.map(worker, jobs, chunksize=8)

    with open(RAW / "extraction.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["group", "forum_id", "source", "status", "word_count", "abstract_found", "backmatter_heading"])
        w.writeheader()
        w.writerows(rows)
    print(f"source={'hf_clean' if use_hf else 'pdf'}; total={len(rows)}", file=sys.stderr)
    print(Counter((r["group"], r["status"].split(":")[0]) for r in rows), file=sys.stderr)


if __name__ == "__main__":
    main()
