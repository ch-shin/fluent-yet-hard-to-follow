"""Observable format checks for desk-rejected papers (ICLR 2027 reasons are not public).

Flags "trivial" desk-rejection causes observable from the manuscript:
  page_limit  main text runs past page 9 (body text on page 10+ before the first back-matter heading:
              ethics/reproducibility/LLM statements, acknowledgments, references, appendix)
  template    first page lacks the "Under review as a conference paper at ICLR <year>" header
  anonymity   first page lacks "Anonymous authors"
  margins     text block extends well outside the ICLR text area (PDF source only; letter paper, 5.5in width)

Supports two sources (--source auto|hf|pdf):
  hf   uses page-delimited poppler text in data/raw/hf/{val2026,dr2027}_direct.parquet (checks page_limit,
       template, anonymity uniformly without hitting OpenReview's 26-PDF/hour limit; margins left blank).
  pdf  uses local PDFs in data/{validation-iclr2026,llm-heavy}/pdf/ (checks all 4 flags).

Validated on ICLR 2026, whose desk-rejection reasons are public (comment categories from `reason_category`).
Outputs data/raw/format_checks_iclr2027.csv, data/raw/format_checks_iclr2026.csv, data/raw/format_check_validation.csv
"""
import argparse
import csv
import re
import sys
from collections import Counter
from multiprocessing import Pool

import numpy as np
import pyarrow.parquet as pq
import pymupdf

from common import BACKMATTER_RE, GROUPS, RAW, VALIDATION_2026, read_jsonl

MAIN_PAGES = 9
LETTER = (612, 792)
TEXT_X0, TEXT_X1, MARGIN_TOL = 108, 504, 18
NUMERIC_RE = re.compile(r"^[\d\s.,]+$")
HEADER_RE = re.compile(r"^(under review as a conference paper at iclr|published as a conference paper at iclr)", re.I)
SMALLCAPS_RE = re.compile(r"\b([A-Z])\s+([A-Z]{2,})\b")
FLAGS = ["page_limit", "template", "anonymity", "margins"]
HF_DIR = RAW / "hf"


def norm_line(text: str) -> str:
    return SMALLCAPS_RE.sub(r"\1\2", text).strip()


def check_pdf(pdf_path, year):
    with pymupdf.open(pdf_path) as doc:
        n_pages = len(doc)
        first = doc[0].get_text() if n_pages else ""
        size = tuple(round(v) for v in doc[0].rect[2:]) if n_pages else (0, 0)
        refs_page, refs_y, x0s, x1s = None, None, [], []
        for pno, page in enumerate(doc):
            for b in page.get_text("dict")["blocks"]:
                for line in b.get("lines", []):
                    text = "".join(s["text"] for s in line["spans"]).strip()
                    if not text or NUMERIC_RE.match(text):
                        continue
                    if refs_page is None and BACKMATTER_RE.match(norm_line(text)):
                        refs_page, refs_y = pno, line["bbox"][1]
                    if pno < MAIN_PAGES and len(text) > 30:
                        x0s.append(line["bbox"][0])
                        x1s.append(line["bbox"][2])
    flags = {}
    flags["page_limit"] = int(refs_page is not None and (refs_page > MAIN_PAGES or (refs_page == MAIN_PAGES and refs_y > 150)))
    flags["template"] = int(not re.search(rf"under review as a conference paper at iclr {year}", first, re.I))
    flags["anonymity"] = int("anonymous author" not in first.lower())
    if x0s:
        lo, hi = np.percentile(x0s, 5), np.percentile(x1s, 95)
        flags["margins"] = int(size != LETTER or lo < TEXT_X0 - MARGIN_TOL or hi > TEXT_X1 + MARGIN_TOL)
    else:
        lo = hi = float("nan")
        flags["margins"] = 0
    return {"source": "pdf", "n_pages": n_pages, "refs_page": (refs_page + 1) if refs_page is not None else "",
            "page_size": f"{size[0]}x{size[1]}", "x0_p5": round(lo, 1), "x1_p95": round(hi, 1), **flags,
            "any_flag": int(any(flags.values()))}


def check_direct_text(text: str, year: int):
    pages = text.split("\f")
    if pages and not pages[-1].strip():
        pages = pages[:-1]
    n_pages = len(pages)
    first = pages[0] if n_pages else ""
    refs_page, pre_chars = None, 0
    for pno, page_txt in enumerate(pages):
        page_chars = 0
        for raw_ln in page_txt.splitlines():
            ln = raw_ln.strip()
            if not ln or NUMERIC_RE.match(ln) or HEADER_RE.match(ln):
                continue
            if refs_page is None and BACKMATTER_RE.match(norm_line(ln)):
                refs_page = pno
                pre_chars = page_chars
                break
            page_chars += len(ln)
        if refs_page is not None:
            break
    # Page 10 (0-indexed 9) with >150 chars of non-header body text before the back-matter heading exceeds 9 pages.
    flags = {
        "page_limit": int(refs_page is not None and (refs_page > MAIN_PAGES or (refs_page == MAIN_PAGES and pre_chars > 150))),
        "template": int(not re.search(rf"under review as a conference paper at iclr {year}", first, re.I)),
        "anonymity": int("anonymous author" not in first.lower()),
    }
    return {
        "source": "hf_direct", "n_pages": n_pages, "refs_page": (refs_page + 1) if refs_page is not None else "",
        "page_size": "", "x0_p5": "", "x1_p95": "",
        "page_limit": flags["page_limit"], "template": flags["template"], "anonymity": flags["anonymity"],
        "margins": "", "any_flag": int(any(flags.values())),
    }


def work_pdf(args):
    fid, path, year = args
    try:
        return {"forum_id": fid, **check_pdf(path, year), "error": ""}
    except Exception as e:
        return {"forum_id": fid, "source": "pdf", "error": str(e)[:200]}


def work_hf(args):
    fid, text, year = args
    try:
        return {"forum_id": fid, **check_direct_text(text, year), "error": ""}
    except Exception as e:
        return {"forum_id": fid, "source": "hf_direct", "error": str(e)[:200]}


def reason_category(comment):
    c = comment.lower()
    if re.search(r"do not refer to real documents|hallucinat|fabricat|non-?existent", c):
        return "fabricated_refs"
    if re.search(r"page limit|exceed\w* .*pages|too long|over length", c):
        return "page_limit"
    if re.search(r"margin|font|spacing|squeez", c):
        return "margins"
    if re.search(r"anonym|author (?:names|identit)|de-?anonym|identif", c):
        return "anonymity"
    if re.search(r"template|format|style file", c):
        return "template"
    if re.search(r"dual submission|duplicate|plagiari|similar papers", c):
        return "dual_submission_or_plagiarism"
    if re.search(r"prompt injection|hidden prompt|llm reading", c):
        return "prompt_injection"
    return "other"


def run(name, rows, pdf_dir, hf_parquet, year, source):
    use_hf = source == "hf" or (source == "auto" and hf_parquet.exists())
    if use_hf:
        tbl = pq.read_table(hf_parquet, columns=["openreview_id", "text"])
        text_map = dict(zip(tbl["openreview_id"].to_pylist(), tbl["text"].to_pylist()))
        jobs = [(r["forum_id"], text_map[r["forum_id"]], year) for r in rows if r["forum_id"] in text_map]
        worker = work_hf
        src_label = f"hf ({hf_parquet.name})"
    else:
        jobs = [(r["forum_id"], pdf_dir / f"{r['forum_id']}.pdf", year) for r in rows if (pdf_dir / f"{r['forum_id']}.pdf").exists()]
        worker = work_pdf
        src_label = f"pdf ({pdf_dir})"

    with Pool(16) as pool:
        out = pool.map(worker, jobs, chunksize=8)
    extra = {r["forum_id"]: r for r in rows}
    for o in out:
        if year == 2026:
            o["reason_category"] = reason_category(extra[o["forum_id"]]["desk_reject_comment"])
    fields = ["forum_id", "source", "n_pages", "refs_page", "page_size", "x0_p5", "x1_p95", *FLAGS, "any_flag", "error"]
    fields += ["reason_category"] if year == 2026 else []
    with open(RAW / f"format_checks_{name}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(out)
    print(f"{name} [{src_label}]: checked {len(out)} of {len(rows)}; any_flag={sum(o.get('any_flag', 0) for o in out)}", file=sys.stderr)
    return out


def validate(out):
    """How well do the flags recover the public ICLR 2026 reasons?"""
    ok = [o for o in out if not o["error"]]
    has_margins = any(o.get("margins") != "" for o in ok)
    active_flags = FLAGS if has_margins else [f for f in FLAGS if f != "margins"]
    trivial = set(active_flags)
    table = []
    for cat, n in Counter(o["reason_category"] for o in ok).most_common():
        sub = [o for o in ok if o["reason_category"] == cat]
        row = {"reason_category": cat, "n": n, "checked_trivial": int(cat in trivial)}
        for f in FLAGS:
            vals = [int(o[f]) for o in sub if o.get(f) != ""]
            row[f"flag_rate_{f}"] = round(float(np.mean(vals)), 3) if vals else ""
        row["flag_rate_any"] = round(float(np.mean([int(o["any_flag"]) for o in sub])), 3)
        table.append(row)
    with open(RAW / "format_check_validation.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    tp = sum(o["any_flag"] and o["reason_category"] in trivial for o in ok)
    fn = sum((not o["any_flag"]) and o["reason_category"] in trivial for o in ok)
    fp = sum(o["any_flag"] and o["reason_category"] not in trivial for o in ok)
    kept = [o["reason_category"] for o in ok if not o["any_flag"]]
    print(f"2026 validation (active={active_flags}): recall of checked trivial={tp / max(tp + fn, 1):.3f}, "
          f"false-flag rate on rest={fp / max(sum(o['reason_category'] not in trivial for o in ok), 1):.3f}; "
          f"composition of unflagged: {Counter(kept).most_common()}", file=sys.stderr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("which", nargs="*", default=["iclr2026", "iclr2027"])
    ap.add_argument("--source", choices=["auto", "hf", "pdf"], default="auto")
    args = ap.parse_args()
    if "iclr2026" in args.which:
        validate(run("iclr2026", read_jsonl(RAW / "iclr2026_desk_rejected_all.jsonl"),
                     VALIDATION_2026 / "pdf", HF_DIR / "val2026_direct.parquet", 2026, args.source))
    if "iclr2027" in args.which:
        run("iclr2027", read_jsonl(RAW / "iclr2027_desk_rejected_all.jsonl"),
            GROUPS["iclr2027_desk_rejected_llm"] / "pdf", HF_DIR / "dr2027_direct.parquet", 2027, args.source)


if __name__ == "__main__":
    main()
