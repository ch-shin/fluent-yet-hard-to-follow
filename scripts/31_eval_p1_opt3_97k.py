"""Fast 8-core sweep ($0) adding finalized P1-Opt3 detectors (`p1_scaf_def_intro`, `p1_intuition_def`,
`p1_lex_dens_intro`, `p1_open_jargon_meth80`) across ALL 97,298 ICLR 2018-2027 papers and all 1,464
controlled cohort papers, and fitting Official `SprocketLab/uws` across all 3 indices.

Outputs (under data/eval_v2/):
  iclr_all_97k_final.parquet
  iclr_all_97k_final_yearly.csv
  controlled_cohorts_final.parquet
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

from metrics.ramp_up import (
    compute_intuition_deficit,
    compute_lexical_density,
    compute_opening_concept_burst,
    compute_pedagogical_scaffolding_deficit,
)
from metrics.section_parser import parse_paper_sections
from metrics.ws_indices import apply_uws_index, fit_uws_index

EVAL_V2 = ROOT / "data" / "eval_v2"
YR_DIR = EVAL_V2 / "iclr_p1opt3_by_year"
YR_DIR.mkdir(parents=True, exist_ok=True)
ALL_YEARS = list(range(2018, 2028))

LOCKED_FINAL = {
    "no_ramp_up": ["p1_scaf_def_intro", "p1_intuition_def", "p1_lex_dens_intro", "p1_open_jargon_meth80"],
    "fluff_and_clutter": ["p2_full_seed_p", "p2_narr_inline_paren", "p2_narr_num_dump"],
    "broken_flow": ["p3_meth_inv_overlap", "p3_exp_inv_overlap", "p3_narr_mattr50"],
}


def _score_opt3(args):
    pid, txt, is_sci = args
    if not txt or len(txt) < 200:
        return None
    secs = parse_paper_sections(txt, is_scislop=is_sci)
    intro = secs.get("introduction", "")
    meth = secs.get("method", "")
    return {
        "paper_id": pid,
        "p1_scaf_def_intro": compute_pedagogical_scaffolding_deficit(intro) if intro else None,
        "p1_intuition_def": compute_intuition_deficit(intro, meth),
        "p1_lex_dens_intro": compute_lexical_density(intro) if intro else None,
        "p1_open_jargon_meth80": compute_opening_concept_burst(meth, n_toks=80) if meth else None,
    }


def update_controlled_cohorts(ex):
    cdf = pd.read_parquet(EVAL_V2 / "controlled_cohorts_v3.parquet")
    drop_old = [c for c in cdf.columns if c.startswith(("uws_", "eq_")) or c in ("p1_scaf_def_intro", "p1_intuition_def", "p1_lex_dens_intro", "p1_open_jargon_meth80")]
    cdf = cdf.drop(columns=drop_old)
    tasks = []
    for pq_name in ("human_omissions.parquet", "dr2027_omissions.parquet"):
        tbl = pq.read_table(ROOT / "data/raw/hf" / pq_name, columns=["openreview_id", "text"]).to_pydict()
        for pid, txt in zip(tbl["openreview_id"], tbl["text"]):
            tasks.append((pid, txt, False))
    prov = pd.read_csv(ROOT / "data/provenance/manifest.csv")
    for pid in prov["paper_id"].unique():
        p = ROOT / "data/provenance/text" / f"{pid}.txt"
        if p.exists():
            tasks.append((pid, p.read_text(), True))
    rows = [r for r in ex.map(_score_opt3, tasks, chunksize=64) if r is not None]
    add = pd.DataFrame(rows).drop_duplicates("paper_id")
    return cdf.merge(add, on="paper_id", how="left")


def main():
    t0 = time.time()
    parts = []
    with ProcessPoolExecutor(max_workers=int(os.getenv("PAPER_SCORE_WORKERS", "8"))) as ex:
        cdf = update_controlled_cohorts(ex)
        print(f"Updated controlled cohorts: {len(cdf)} rows", flush=True)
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
                    tasks.append((pid, txt, False))
                for res in ex.map(_score_opt3, tasks, chunksize=256):
                    if res is not None:
                        res["year"] = yr
                        yr_rows.append(res)
            ydf = pd.DataFrame(yr_rows)
            ydf.to_parquet(ck, index=False, compression="snappy")
            parts.append(ydf)
            print(f"ICLR {yr}: scored {len(ydf):6,d} papers in {time.time()-ty:5.1f}s", flush=True)

    add97 = pd.concat(parts, ignore_index=True).drop_duplicates(["paper_id", "year"])
    df97 = pd.read_parquet(EVAL_V2 / "iclr_all_97k_v3.parquet")
    drop_old = [c for c in df97.columns if c.startswith(("uws_", "eq_")) or c in ("p1_scaf_def_intro", "p1_intuition_def", "p1_lex_dens_intro", "p1_open_jargon_meth80")]
    df97 = df97.drop(columns=drop_old).merge(add97, on=["paper_id", "year"], how="left")

    print("\n=== OFFICIAL SPROCKETLAB/UWS FINAL FIT ON ALL 97,298 ICLR PAPERS ===", flush=True)
    for k, cols in LOCKED_FINAL.items():
        ft = fit_uws_index(df97, cols, name=k, method="metric_triplet")
        fc = fit_uws_index(df97, cols, name=k, method="gaussian_clm_triplet")
        df97[f"uws_tri_{k}"], df97[f"eq_{k}"] = apply_uws_index(df97, ft)
        df97[f"uws_clm_{k}"], _ = apply_uws_index(df97, fc)
        cdf[f"uws_tri_{k}"], cdf[f"eq_{k}"] = apply_uws_index(cdf, ft)
        cdf[f"uws_clm_{k}"], _ = apply_uws_index(cdf, fc)
        print(f"  [{k}] corr={ft.pairwise_corr}", flush=True)
        print(f"    Metric Triplet w={ft.weights}", flush=True)
        print(f"    Gaussian UWS   thetas={fc.thetas} | w={fc.weights}", flush=True)

    df97.to_parquet(EVAL_V2 / "iclr_all_97k_final.parquet", index=False, compression="snappy")
    cdf.to_parquet(EVAL_V2 / "controlled_cohorts_final.parquet", index=False, compression="snappy")

    scols = [
        "uws_clm_no_ramp_up", "uws_clm_fluff_and_clutter", "uws_clm_broken_flow",
        "uws_tri_no_ramp_up", "uws_tri_fluff_and_clutter", "uws_tri_broken_flow",
        "eq_no_ramp_up", "eq_fluff_and_clutter", "eq_broken_flow",
        "p1_scaf_def_intro", "p1_intuition_def", "p1_lex_dens_intro", "p1_open_jargon_meth80",
        "p2_full_seed_p", "p2_narr_inline_paren", "p2_narr_num_dump",
        "p3_meth_inv_overlap", "p3_exp_inv_overlap", "p3_narr_mattr50",
    ]
    agg = {f"{c}_mean": (c, "mean") for c in scols}
    agg.update({f"{c}_sem": (c, "sem") for c in scols})
    df97.groupby("year").agg(n_papers=("paper_id", "count"), **agg).round(5).to_csv(EVAL_V2 / "iclr_all_97k_final_yearly.csv")

    print(f"\nALL DONE in {time.time()-t0:.1f}s!", flush=True)
    print("\n=== 97,298-PAPER YEARLY OFFICIAL GAUSSIAN UWS MEANS ===", flush=True)
    print(df97.groupby("year")[["uws_clm_no_ramp_up", "uws_clm_fluff_and_clutter", "uws_clm_broken_flow"]].mean().round(4).to_string(), flush=True)
    print("\n=== CONTROLLED COHORTS (ALL 5 COHORTS ON EXACT 97k-FITTED OFFICIAL GAUSSIAN UWS) ===", flush=True)
    print(cdf.groupby("cohort")[["uws_clm_no_ramp_up", "uws_clm_fluff_and_clutter", "uws_clm_broken_flow"]].mean().reindex(
        ["iclr_human_pre2023", "fars_paired_human", "iclr2027_desk_rejected", "agents4science_cs", "fars_ai"]
    ).round(3).to_string(), flush=True)


if __name__ == "__main__":
    main()
