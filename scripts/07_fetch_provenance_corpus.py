"""Fetch provenance-confirmed AI paper corpus (Option 1): SciSlopBench + FARS human reviews.

Downloads:
  1. yerim0210/Scientific_Slop (pairs.parquet, papers.parquet, scores.parquet) -> data/provenance/scislop/
  2. analemma-ai/fars-a-reviews (all available data/FA*/human_review.json)      -> data/provenance/fars_human_reviews.{csv,jsonl}

Produces:
  data/provenance/text/<paper_id>.txt       extracted main-body text for all SciSlopBench papers
  data/provenance/manifest.csv              unified table joining pairs, scores, word counts, and FARS human review scores
  data/provenance/summary.json              corpus breakdown (sources, domains, human anchor years, word counts)
"""
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import requests

from common import DATA, count_words, retry

PROV = DATA / "provenance"
SCISLOP_DIR = PROV / "scislop"
TEXT_DIR = PROV / "text"

SCISLOP_BASE = "https://huggingface.co/datasets/yerim0210/Scientific_Slop/resolve/main/data"
FARS_API = "https://huggingface.co/api/datasets/analemma-ai/fars-a-reviews/tree/main/data"
FARS_RAW = "https://huggingface.co/datasets/analemma-ai/fars-a-reviews/resolve/main"


def download_file(url: str, dest):
    if dest.exists() and dest.stat().st_size > 0:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    def _get():
        r = requests.get(url, timeout=120)
        r.raise_for_status()
        dest.write_bytes(r.content)
    retry(_get, tries=4, wait=3)


def fetch_fars_reviews():
    out_csv = PROV / "fars_human_reviews.csv"
    out_jsonl = PROV / "fars_human_reviews.jsonl"
    if out_csv.exists() and out_jsonl.exists():
        return pd.read_csv(out_csv)

    entries = retry(lambda: requests.get(FARS_API, timeout=60).json(), tries=4, wait=3)
    codes = sorted(e["path"].split("/")[-1] for e in entries if e.get("type") == "directory")

    def _fetch_one(code):
        url = f"{FARS_RAW}/data/{code}/human_review.json"
        r = requests.get(url, timeout=30)
        if r.status_code == 404:
            return None
        r.raise_for_status()
        return code, r.json()

    rows_summary, raw_records = [], []
    with ThreadPoolExecutor(12) as ex:
        for res in ex.map(_fetch_one, codes):
            if not res:
                continue
            code, data = res
            reviews = data.get("reviews") or []
            if not reviews:
                continue
            raw_records.append({"code": code, **data})
            score_keys = ("rating", "confidence", "soundness", "presentation", "contribution")
            agg = {"pair_id": code, "n_human_reviews": len(reviews)}
            for k in score_keys:
                vals = [rev.get("scores", {}).get(k) for rev in reviews if isinstance(rev.get("scores", {}).get(k), (int, float))]
                agg[f"human_{k}_mean"] = round(float(np.mean(vals)), 3) if vals else np.nan
            weaknesses = [str((rev.get("content") or {}).get("weaknesses") or "").strip() for rev in reviews]
            agg["human_weaknesses_joined"] = "\n---\n".join(w for w in weaknesses if w)
            rows_summary.append(agg)

    PROV.mkdir(parents=True, exist_ok=True)
    with open(out_jsonl, "w") as f:
        for rec in raw_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    df = pd.DataFrame(rows_summary).sort_values("pair_id")
    df.to_csv(out_csv, index=False)
    print(f"FARS human reviews fetched: {len(df)} papers, {int(df['n_human_reviews'].sum())} reviews")
    return df


def main():
    SCISLOP_DIR.mkdir(parents=True, exist_ok=True)
    TEXT_DIR.mkdir(parents=True, exist_ok=True)

    for fn in ("pairs.parquet", "papers.parquet", "scores.parquet"):
        print(f"Fetching SciSlopBench {fn}...", flush=True)
        download_file(f"{SCISLOP_BASE}/{fn}", SCISLOP_DIR / fn)

    pairs = pd.read_parquet(SCISLOP_DIR / "pairs.parquet")
    papers = pd.read_parquet(SCISLOP_DIR / "papers.parquet")
    scores = pd.read_parquet(SCISLOP_DIR / "scores.parquet")
    fars_rev = fetch_fars_reviews()

    # Write extracted plain-text main body for every paper in SciSlopBench
    text_col = "body_txt" if "body_txt" in papers.columns else next(c for c in papers.columns if "txt" in c)
    id_col = "paper_id" if "paper_id" in papers.columns else papers.columns[0]
    wc_map = {}
    for row in papers[[id_col, text_col]].itertuples(index=False):
        pid, txt = row[0], row[1] or ""
        (TEXT_DIR / f"{pid}.txt").write_text(txt)
        wc_map[pid] = count_words(txt)

    # Build unified per-paper manifest combining scores, pair metadata, word counts, and FARS human review ratings
    pair_meta = pairs[[
        "pair_id", "source", "ai_paper_id", "human_paper_id", "ai_title", "human_title",
        "human_venue", "human_v1_year", "contribution_type", "topic",
        "human_pangram_ai_fraction", "a4s_decision", "a4s_ai_involvement",
    ]].copy()

    # Deduplicate scores per paper_id (keep first pair link if a human anchor is reused)
    man = scores.merge(pair_meta, on=["pair_id", "source"], how="left")
    man["title"] = np.where(man["role"] == "ai", man["ai_title"], man["human_title"])
    man["year"] = np.where(man["role"] == "ai", 2025, man["human_v1_year"])
    man["venue"] = np.where(man["role"] == "ai", man["source"], man["human_venue"])
    man["word_count"] = man["paper_id"].map(wc_map)
    man["text_path"] = man["paper_id"].map(lambda pid: f"data/provenance/text/{pid}.txt")

    # Attach FARS human expert review scores to AI FARS papers
    fars_scores_cols = [c for c in fars_rev.columns if c != "human_weaknesses_joined"]
    man = man.merge(fars_rev[fars_scores_cols], on="pair_id", how="left")
    for c in fars_scores_cols:
        if c != "pair_id":
            man.loc[man["role"] != "ai", c] = np.nan

    keep_cols = [
        "paper_id", "pair_id", "source", "role", "label", "title", "year", "venue",
        "topic", "contribution_type", "word_count", "text_path",
        "scislop_aggregate", "scislop_macro_redund", "scislop_xsec_ref",
        "scislop_argument_graph", "scislop_citation", "scislop_fig_exposition", "scislop_evidence_gap",
        "pangram", "binoculars", "detectgpt", "fast_detectgpt",
        "a4s_decision", "a4s_ai_involvement",
        "n_human_reviews", "human_rating_mean", "human_soundness_mean",
        "human_presentation_mean", "human_contribution_mean", "human_confidence_mean",
    ]
    man = man[[c for c in keep_cols if c in man.columns]]
    man.to_csv(PROV / "manifest.csv", index=False)

    # Summary statistics
    ai_df = man[man["role"] == "ai"]
    hu_df = man[man["role"] == "human"].drop_duplicates("paper_id")
    hu_years = hu_df["year"].value_counts().sort_index().to_dict()
    summary = {
        "total_pair_rows": len(pairs),
        "unique_papers_written": len(wc_map),
        "ai_papers_by_source": ai_df["source"].value_counts().to_dict(),
        "ai_word_count_median": int(ai_df["word_count"].median()),
        "ai_word_count_mean": int(round(ai_df["word_count"].mean())),
        "human_unique_anchors": len(hu_df),
        "human_anchor_pre2023": int((hu_df["year"] <= 2022).sum()),
        "human_anchor_post2022": int((hu_df["year"] >= 2023).sum()),
        "human_anchor_years": {str(int(k)): int(v) for k, v in hu_years.items() if pd.notna(k)},
        "human_word_count_median": int(hu_df["word_count"].median()),
        "fars_with_human_reviews": int(ai_df["n_human_reviews"].notna().sum()),
        "topics_top10": ai_df["topic"].value_counts().head(10).to_dict(),
    }
    (PROV / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
