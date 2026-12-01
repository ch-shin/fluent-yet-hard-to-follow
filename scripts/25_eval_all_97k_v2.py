"""Score ALL 97,298 ICLR 2018-2027 papers AND all controlled provenance cohorts using our
locked Iteration-2 deterministic 3-index metrics (header/backmatter stripped, $0 LLM cost).

Checkpoints each ICLR year to `data/eval_v2/iclr_det_v2_by_year/iclr_{year}.parquet`.

Outputs (under data/eval_v2/):
  controlled_cohorts_v2.parquet     Human ICLR (500), DR2027 (500), A4S CS (178), FARS AI (143), FARS Human (143)
  iclr_all_97k_v2.parquet           ALL ~97,298 ICLR 2018-2027 papers
  iclr_all_97k_v2_yearly.csv        Exact yearly means, SEMs, and official UWS index trajectories
"""
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from common import fetch_omissions

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from metrics.clutter import compute_inline_paren_clutter, compute_prose_num_dump, compute_trivia_rate
from metrics.passage_utils import WORD_RE, split_sentences
from metrics.ramp_up import compute_clean_acronym_rate, compute_inv_def_scaffold
from metrics.section_parser import compute_all_deterministic, compute_mattr, parse_paper_sections, strip_backmatter_and_headers
from metrics.ws_indices import apply_uws_index, fit_uws_index

EVAL_V2 = ROOT / "data" / "eval_v2"
YR_DIR = EVAL_V2 / "iclr_det_v2_by_year"
YR_DIR.mkdir(parents=True, exist_ok=True)
ALL_YEARS = list(range(2018, 2028))


def score_paper_v2(pid: str, meta_val, txt: str, is_scislop: bool = False) -> dict | None:
    if not txt or len(txt) < 200:
        return None
    # The archived v2 measurements predate placeholder removal in the parser.
    full_c = strip_backmatter_and_headers(txt, strip_placeholders=False)
    secs = parse_paper_sections(txt, is_scislop=is_scislop, strip_placeholders=False)
    row = {
        "paper_id": pid, "meta": meta_val,
        "has_method": "method" in secs, "has_experiments": "experiments" in secs,
        "has_intro": "introduction" in secs, "has_abstract": "abstract" in secs,
        "full_words": len(WORD_RE.findall(full_c)),
    }

    # --- PILLAR 1: NO RAMP-UP ---
    p1_full_acr, full_n_acr = compute_clean_acronym_rate(full_c, already_clean=True)
    row["p1_full_acr"] = p1_full_acr
    row["p1_full_n_acr"] = full_n_acr

    if "method" in secs:
        mp = secs["method"]
        prior = " ".join(secs.get(s, "") for s in ("abstract", "introduction", "related_work"))
        msents = split_sentences(mp)
        m_acr, m_n_acr = compute_clean_acronym_rate(mp, prior_context=prior, already_clean=True)
        row["p1_meth_acr"] = m_acr
        row["p1_meth_n_acr"] = m_n_acr
        row["p1_meth_inv_scaffold"] = compute_inv_def_scaffold(mp, msents)
        mdet = compute_all_deterministic(mp, msents, prior_context=prior)
        row["p3_meth_inv_overlap"] = round(1.0 - mdet["adj_lexical_overlap"], 4)
        row["p3_meth_mattr50"] = compute_mattr(mp, window=50)
        row["p3_meth_ttr"] = mdet["type_token_ratio"]
        row["p3_meth_inv_conn"] = round(1.0 - mdet["discourse_marker_rate"], 4)
        row["m_flesch_kincaid_grade"] = mdet["flesch_kincaid_grade"]

    if "introduction" in secs:
        row["p1_intro_inv_scaffold"] = compute_inv_def_scaffold(secs["introduction"])

    # --- PILLAR 2: FLUFF & CLUTTER ---
    ftr = compute_trivia_rate(full_c, sentences=[])
    row["p2_full_seed_p"] = ftr["trivia_stat_seed_per_100w"]
    row["p2_full_hyper_comp"] = ftr["trivia_hyper_compute_per_100w"]
    row["p2_full_inline_paren"] = compute_inline_paren_clutter(full_c)

    narr_txt = " ".join(secs.get(s, "") for s in ("abstract", "introduction", "method"))
    if narr_txt.strip():
        row["p2_narr_inline_paren"] = compute_inline_paren_clutter(narr_txt)
        row["p2_narr_num_dump"] = compute_prose_num_dump(narr_txt)
        row["p3_narr_mattr50"] = compute_mattr(narr_txt, window=50)

    if "abstract" in secs:
        row["p2_abs_seed_p"] = compute_trivia_rate(secs["abstract"], sentences=[])["trivia_stat_seed_per_100w"]

    if "experiments" in secs:
        ep = secs["experiments"]
        esents = split_sentences(ep)
        edet = compute_all_deterministic(ep, esents)
        row["p2_exp_seed_p"] = compute_trivia_rate(ep, sentences=[])["trivia_stat_seed_per_100w"]
        row["p3_exp_inv_overlap"] = round(1.0 - edet["adj_lexical_overlap"], 4)

    return row


def _worker_iclr(args):
    pid, yr, txt = args
    r = score_paper_v2(pid, yr, txt, is_scislop=False)
    if r is not None:
        r["year"] = int(r.pop("meta"))
    return r


def _worker_cohort(args):
    pid, cohort, txt, is_sci, pres = args
    r = score_paper_v2(pid, cohort, txt, is_scislop=is_sci)
    if r is not None:
        r["cohort"] = r.pop("meta")
        r["human_presentation_mean"] = pres
    return r


def score_controlled_cohorts(ex):
    tasks = []
    for cname, pq_name in [("iclr_human_pre2023", "human_omissions.parquet"), ("iclr2027_desk_rejected", "dr2027_omissions.parquet")]:
        tbl = pq.read_table(ROOT / "data/raw/hf" / pq_name, columns=["openreview_id", "text"]).to_pydict()
        for pid, txt in zip(tbl["openreview_id"], tbl["text"]):
            tasks.append((pid, cname, txt, False, np.nan))
    prov = pd.read_csv(ROOT / "data/provenance/manifest.csv")
    specs = [
        ("agents4science_cs", prov[(prov["source"] == "agents4science") & (prov["role"] == "ai") & (prov["topic"].fillna("").str.contains("Computer|Data", case=False))]),
        ("fars_ai", prov[(prov["source"] == "fars") & (prov["role"] == "ai")]),
        ("fars_paired_human", prov[(prov["source"] == "fars") & (prov["role"] == "human")]),
    ]
    for cname, sub in specs:
        for _, rec in sub.iterrows():
            p = ROOT / "data/provenance/text" / f"{rec['paper_id']}.txt"
            if p.exists():
                tasks.append((rec["paper_id"], cname, p.read_text(), True, rec.get("human_presentation_mean", np.nan)))
    rows = [r for r in ex.map(_worker_cohort, tasks, chunksize=32) if r is not None]
    cdf = pd.DataFrame(rows)
    cdf.to_parquet(EVAL_V2 / "controlled_cohorts_v2.parquet", index=False, compression="snappy")
    print(f"Scored controlled cohorts: {cdf.groupby('cohort').size().to_dict()}", flush=True)
    return cdf


def main():
    t0 = time.time()
    parts = []
    with ProcessPoolExecutor(max_workers=int(os.getenv("PAPER_SCORE_WORKERS", "8"))) as ex:
        score_controlled_cohorts(ex)
        for yr in ALL_YEARS:
            ck = YR_DIR / f"iclr_{yr}.parquet"
            if ck.exists():
                ydf = pd.read_parquet(ck)
                parts.append(ydf)
                print(f"ICLR {yr}: loaded {len(ydf):6,d} from checkpoint", flush=True)
                continue
            ty = time.time()
            archive = fetch_omissions(yr)
            yr_rows = []
            pf = pq.ParquetFile(archive)
            seen = set()
            for rg in range(pf.num_row_groups):
                tbl = pf.read_row_group(rg, columns=["openreview_id", "text"]).to_pydict()
                tasks = []
                for pid, txt in zip(tbl["openreview_id"], tbl["text"]):
                    if pid in seen:
                        continue
                    seen.add(pid)
                    tasks.append((pid, yr, txt))
                for res in ex.map(_worker_iclr, tasks, chunksize=128):
                    if res is not None:
                        yr_rows.append(res)
            ydf = pd.DataFrame(yr_rows)
            ydf.to_parquet(ck, index=False, compression="snappy")
            parts.append(ydf)
            print(f"ICLR {yr}: scored {len(ydf):6,d} papers in {time.time()-ty:5.1f}s", flush=True)

    df = pd.concat(parts, ignore_index=True)

    # Fit Official SprocketLab/uws (both Metric Triplet & Gaussian CLM) across ALL 97k papers!
    LOCKED = {
        "no_ramp_up": ["p1_full_acr", "p1_meth_acr", "p1_intro_inv_scaffold", "p1_meth_inv_scaffold"],
        "fluff_and_clutter": ["p2_full_seed_p", "p2_narr_inline_paren", "p2_narr_num_dump"],
        "broken_flow": ["p3_meth_inv_overlap", "p3_exp_inv_overlap", "p3_narr_mattr50"],
    }
    print("\n=== OFFICIAL SPROCKETLAB/UWS FIT ON ALL 97,298 ICLR PAPERS ===", flush=True)
    for k, cols in LOCKED.items():
        ft = fit_uws_index(df, cols, name=k, method="metric_triplet")
        fc = fit_uws_index(df, cols, name=k, method="gaussian_clm_triplet")
        df[f"uws_tri_{k}"], df[f"eq_{k}"] = apply_uws_index(df, ft)
        df[f"uws_clm_{k}"], _ = apply_uws_index(df, fc)
        print(f"  [{k}] corr={ft.pairwise_corr}", flush=True)
        print(f"    Metric Triplet w={ft.weights}", flush=True)
        print(f"    Gaussian CLM   thetas={fc.thetas} | w={fc.weights}", flush=True)

    out_pq = EVAL_V2 / "iclr_all_97k_v2.parquet"
    df.to_parquet(out_pq, index=False, compression="snappy")

    # Save exact yearly summary CSV
    scols = [
        "uws_clm_no_ramp_up", "uws_clm_fluff_and_clutter", "uws_clm_broken_flow",
        "uws_tri_no_ramp_up", "uws_tri_fluff_and_clutter", "uws_tri_broken_flow",
        "eq_no_ramp_up", "eq_fluff_and_clutter", "eq_broken_flow",
        "p1_full_acr", "p1_meth_acr", "p1_intro_inv_scaffold", "p1_meth_inv_scaffold",
        "p2_full_seed_p", "p2_narr_inline_paren", "p2_narr_num_dump", "p2_abs_seed_p", "p2_exp_seed_p",
        "p3_meth_inv_overlap", "p3_exp_inv_overlap", "p3_narr_mattr50", "p3_meth_mattr50",
    ]
    agg = {f"{c}_mean": (c, "mean") for c in scols}
    agg.update({f"{c}_sem": (c, "sem") for c in scols})
    yr_sum = df.groupby("year").agg(n_papers=("paper_id", "count"), n_method=("has_method", "sum"), **agg).round(5)
    yr_sum.to_csv(EVAL_V2 / "iclr_all_97k_v2_yearly.csv")

    print(f"\nALL DONE in {time.time()-t0:.1f}s! Saved {len(df):,d} papers -> {out_pq} ({out_pq.stat().st_size/1e6:.1f} MB)", flush=True)
    print(df.groupby("year")[["uws_clm_no_ramp_up", "uws_clm_fluff_and_clutter", "uws_clm_broken_flow", "uws_tri_no_ramp_up", "uws_tri_fluff_and_clutter", "uws_tri_broken_flow"]].mean().round(4).to_string(), flush=True)


if __name__ == "__main__":
    main()
