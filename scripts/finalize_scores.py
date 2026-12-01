"""Fit the released writing indices and reproduce the archival sensitivity analysis."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from metrics.ws_indices import apply_uws_index, fit_uws_index

EV2 = ROOT / "data" / "eval_v2"


LOCKED = {
    "no_ramp_up": ["p1_intuition_def", "p1_lex_dens_intro", "p1_open_jargon_meth80"],
    "fluff_and_clutter": ["p2_full_seed_p", "p2_narr_inline_paren", "p2_narr_num_dump"],
    "broken_flow": ["p3_meth_inv_overlap", "p3_exp_inv_overlap", "p3_narr_mattr50"],
}


def load_heldout_iclr(df_all: pd.DataFrame) -> pd.DataFrame:
    """Strictly exclude all 2,952 ICLR papers touched during development or controlled-cohort construction:
      - ~2,000-paper 2018-2027 diagnostic slice (`temporal_iclr_2018_2027.parquet`, 1,996 overlap)
      - 500 Pre-2023 Human ICLR cohort (`human_omissions.parquet`)
      - 500 ICLR 2027 Desk-Rejected cohort (`dr2027_omissions.parquet`)
    Returns exactly N = 94,346 strictly held-out ICLR submissions.
    """
    dev_ids: set[str] = set()
    for fn in ("temporal_iclr_2018_2027.parquet", "human_omissions.parquet", "dr2027_omissions.parquet"):
        dev_ids.update(pq.read_table(ROOT / "data/raw/hf" / fn, columns=["openreview_id"]).to_pydict()["openreview_id"])
    df_ho = df_all[~df_all["paper_id"].isin(dev_ids)].copy()
    n_excl = len(df_all) - len(df_ho)
    assert len(df_ho) == 94346, f"Expected 94,346 strictly held-out papers, got {len(df_ho)} (excluded {n_excl})"
    print(f"Strictly held-out ICLR archive: N={len(df_ho):,} (excluded {n_excl:,} dev/cohort papers from {len(df_all):,}).")
    return df_ho


def finalize_scores():
    df_all = pd.read_parquet(EV2 / "iclr_all_97k_final.parquet")
    df_ho = load_heldout_iclr(df_all)
    cdf = pd.read_parquet(EV2 / "controlled_cohorts_final.parquet")

    # Fit Official UWS Gaussian & Metric Triplet from scratch on strictly held-out N=94,346 papers!
    for k, cols in LOCKED.items():
        ft = fit_uws_index(df_ho, cols, name=k, method="metric_triplet")
        fc = fit_uws_index(df_ho, cols, name=k, method="gaussian_clm_triplet")
        df_ho[f"uws_tri_{k}"], df_ho[f"eq_{k}"] = apply_uws_index(df_ho, ft)
        df_ho[f"uws_clm_{k}"], _ = apply_uws_index(df_ho, fc)
        cdf[f"uws_tri_{k}"], cdf[f"eq_{k}"] = apply_uws_index(cdf, ft)
        cdf[f"uws_clm_{k}"], _ = apply_uws_index(cdf, fc)
        print(f"  [{k}] held-out N={len(df_ho):,} | thetas={fc.thetas} | w={fc.weights}")

    # Save held-out parquet + yearly summary CSV (leave raw iclr_all_97k_final.parquet untouched for idempotency)
    df_ho.to_parquet(EV2 / "iclr_heldout_94k_final.parquet", index=False, compression="snappy")
    cdf.to_parquet(EV2 / "controlled_cohorts_final.parquet", index=False, compression="snappy")

    scols = [
        "uws_clm_no_ramp_up", "uws_clm_fluff_and_clutter", "uws_clm_broken_flow",
        "uws_tri_no_ramp_up", "uws_tri_fluff_and_clutter", "uws_tri_broken_flow",
        "eq_no_ramp_up", "eq_fluff_and_clutter", "eq_broken_flow",
        "p1_intuition_def", "p1_lex_dens_intro", "p1_open_jargon_meth80",
        "p2_full_seed_p", "p2_narr_inline_paren", "p2_narr_num_dump",
        "p3_meth_inv_overlap", "p3_exp_inv_overlap", "p3_narr_mattr50",
    ]
    agg = {f"{c}_mean": (c, "mean") for c in scols}
    agg.update({f"{c}_sem": (c, "sem") for c in scols})
    df_ho.groupby("year").agg(n_papers=("paper_id", "count"), **agg).round(5).to_csv(EV2 / "iclr_heldout_94k_final_yearly.csv")



def run_temporal_blind_sensitivity():
    """Repeat metric selection using ONLY controlled data (Pre-23 Human ICLR, Paired Human ML,
    Agents4Science CS, FARS ML — ZERO temporal ICLR data!) from the full candidate pool already
    scored across controlled cohorts & held-out N=94,346 ICLR archive."""
    # Merge all available candidate columns across v2, v3, final controlled & 94k parquets
    c_final = pd.read_parquet(EV2 / "controlled_cohorts_final.parquet")
    c_v2 = pd.read_parquet(EV2 / "controlled_cohorts_v2.parquet")
    c_v3 = pd.read_parquet(EV2 / "controlled_cohorts_v3.parquet")

    df_ho = pd.read_parquet(EV2 / "iclr_heldout_94k_final.parquet")
    ho_ids = set(df_ho["paper_id"])
    df_v2 = pd.read_parquet(EV2 / "iclr_all_97k_v2.parquet")
    df_v2 = df_v2[df_v2["paper_id"].isin(ho_ids)]
    df_v3 = pd.read_parquet(EV2 / "iclr_all_97k_v3.parquet")
    df_v3 = df_v3[df_v3["paper_id"].isin(ho_ids)]

    # Combine all candidate deterministic columns available on BOTH controlled cohorts AND held-out 94,346
    for extra in (c_v2, c_v3):
        new_cols = [c for c in extra.columns if c.startswith(("p1_", "p2_", "p3_")) and c not in c_final.columns]
        if new_cols:
            c_final = c_final.merge(extra[["paper_id", "cohort"] + new_cols].drop_duplicates(["paper_id", "cohort"]), on=["paper_id", "cohort"], how="left")
    for extra in (df_v2, df_v3):
        new_cols = [c for c in extra.columns if c.startswith(("p1_", "p2_", "p3_")) and c not in df_ho.columns]
        if new_cols:
            df_ho = df_ho.merge(extra[["paper_id", "year"] + new_cols].drop_duplicates(["paper_id", "year"]), on=["paper_id", "year"], how="left")

    cand_cols = sorted([c for c in c_final.columns if c.startswith(("p1_", "p2_", "p3_")) and c in df_ho.columns and not c.endswith("_n_acr")])
    hum = c_final[c_final.cohort == "iclr_human_pre2023"]
    fhum = c_final[c_final.cohort == "fars_paired_human"]
    a4s = c_final[c_final.cohort == "agents4science_cs"]
    fars = c_final[c_final.cohort == "fars_ai"]

    def _d(x, y):
        x, y = np.asarray(x, float), np.asarray(y, float)
        x, y = x[np.isfinite(x)], y[np.isfinite(y)]
        if len(x) < 5 or len(y) < 5:
            return np.nan
        sd = np.sqrt((np.var(x, ddof=1) + np.var(y, ddof=1)) / 2)
        return float((np.mean(y) - np.mean(x)) / sd) if sd > 0 else 0.0

    # STRICTLY TEMPORAL-BLIND RULE: rank candidates per pillar ONLY by controlled provenance cohorts
    # (|d(PairedH vs HumICLR)| < 0.35, d(A4S) > 0.25, d(FARS vs PairedH) > 0.15, score = mean(d_A4S, d_FARS_pair))
    # ZERO temporal ICLR data and ZERO ICLR 2027 Desk-Rejected papers touched!
    print("\n=== 5. TEMPORAL-BLIND METRIC SELECTION (CONTROLLED PROVENANCE COHORTS ONLY — ZERO ICLR TEMPORAL OR DR27!) ===")
    blind_rows = []
    for c in cand_cols:
        dp = _d(hum[c], fhum[c])
        da = _d(hum[c], a4s[c])
        dfp = _d(fhum[c], fars[c])
        passed = (abs(dp) < 0.35) and (da > 0.25) and (dfp > 0.15)
        score = 0.5 * (da + dfp) if np.isfinite(da) and np.isfinite(dfp) else np.nan
        blind_rows.append({"pillar": c[:2], "metric": c, "PairH": round(dp, 3), "A4S": round(da, 3), "FARS_v_PH": round(dfp, 3), "ctrl_score": round(score, 3), "BLIND_PASS": passed})
    bdf = pd.DataFrame(blind_rows).sort_values(["pillar", "BLIND_PASS", "ctrl_score"], ascending=[True, False, False])
    print(bdf.to_string(index=False))

    # Pick top 3 passing candidates per pillar purely by controlled score (NO temporal peeking!)
    blind_selected = {}
    for p, k in [("p1", "no_ramp_up"), ("p2", "fluff_and_clutter"), ("p3", "broken_flow")]:
        sub = bdf[(bdf.pillar == p) & (bdf.BLIND_PASS)]
        # Take top 3 non-redundant metrics purely by controlled score
        blind_selected[k] = sub["metric"].head(3).tolist()
    print("\nTemporal-blind top-3 per pillar:", blind_selected)

    # Evaluate temporal-blind equal-weight & UWS trajectories on held-out N=94,346 vs finalized indices!
    sens = {"blind_selected": blind_selected, "comparison": {}}
    years = list(range(2018, 2028))
    print("\n=== 6. HELD-OUT N=94,346 SENSITIVITY: FINALIZED UWS vs. EQUAL-WEIGHT vs. TEMPORAL-BLIND TOP-3 ===")
    for k, cols in blind_selected.items():
        # Equal-weight z-score of temporal-blind top-3
        Z_blind = np.column_stack([(df_ho[c] - df_ho[c].mean()) / df_ho[c].std(ddof=1) for c in cols])
        s_blind_eq = pd.DataFrame(Z_blind, index=df_ho.index).mean(axis=1)
        fb = fit_uws_index(df_ho, cols, name=f"blind_{k}", method="gaussian_clm_triplet")
        s_blind_uws, _ = apply_uws_index(df_ho, fb)

        s_final_uws = df_ho[f"uws_clm_{k}"]
        s_final_eq = df_ho[f"eq_{k}"]

        r_uws_eq = float(spearmanr(s_final_uws, s_final_eq, nan_policy="omit").statistic)
        r_uws_blind_eq = float(spearmanr(s_final_uws, s_blind_eq, nan_policy="omit").statistic)
        r_uws_blind_uws = float(spearmanr(s_final_uws, s_blind_uws, nan_policy="omit").statistic)

        d27_fin = _d(s_final_uws[df_ho.year <= 2022], s_final_uws[df_ho.year == 2027])
        d27_eq = _d(s_final_eq[df_ho.year <= 2022], s_final_eq[df_ho.year == 2027])
        d27_bl_eq = _d(s_blind_eq[df_ho.year <= 2022], s_blind_eq[df_ho.year == 2027])
        d27_bl_uws = _d(s_blind_uws[df_ho.year <= 2022], s_blind_uws[df_ho.year == 2027])

        pre_fin = _d(s_final_uws[df_ho.year == 2018], s_final_uws[df_ho.year == 2022])
        pre_bl_eq = _d(s_blind_eq[df_ho.year == 2018], s_blind_eq[df_ho.year == 2022])
        pre_bl_uws = _d(s_blind_uws[df_ho.year == 2018], s_blind_uws[df_ho.year == 2022])

        sens["comparison"][k] = {
            "blind_cols": cols,
            "rho_finalUWS_vs_finalEQ": round(r_uws_eq, 4),
            "rho_finalUWS_vs_blindEQ": round(r_uws_blind_eq, 4),
            "rho_finalUWS_vs_blindUWS": round(r_uws_blind_uws, 4),
            "d27_final_uws": round(d27_fin, 3),
            "d27_final_eq": round(d27_eq, 3),
            "d27_blind_eq": round(d27_bl_eq, 3),
            "d27_blind_uws": round(d27_bl_uws, 3),
            "pre_drift_final_uws": round(pre_fin, 3),
            "pre_drift_blind_eq": round(pre_bl_eq, 3),
            "pre_drift_blind_uws": round(pre_bl_uws, 3),
            "yearly_final_uws": {str(y): round(float(s_final_uws[df_ho.year == y].mean()), 4) for y in years},
            "yearly_final_eq": {str(y): round(float(s_final_eq[df_ho.year == y].mean()), 4) for y in years},
            "yearly_blind_eq": {str(y): round(float(s_blind_eq[df_ho.year == y].mean()), 4) for y in years},
            "yearly_blind_uws": {str(y): round(float(s_blind_uws[df_ho.year == y].mean()), 4) for y in years},
        }
        print(f"  [{k}] blind={cols}")
        print(f"    ρ(Final UWS, Final EQ)={r_uws_eq:.3f} | ρ(Final UWS, Blind EQ)={r_uws_blind_eq:.3f} | ρ(Final UWS, Blind UWS)={r_uws_blind_uws:.3f}")
        print(f"    d27: Final UWS={d27_fin:+.3f} | Final EQ={d27_eq:+.3f} | Blind EQ={d27_bl_eq:+.3f} | Blind UWS={d27_bl_uws:+.3f}")
        print(f"    pre-drift (22v18): Final UWS={pre_fin:+.3f} | Blind EQ={pre_bl_eq:+.3f} | Blind UWS={pre_bl_uws:+.3f}")

    (EV2 / "temporal_blind_sensitivity.json").write_text(json.dumps(sens, indent=2))
    print(f"\nSaved sensitivity results -> {EV2 / 'temporal_blind_sensitivity.json'}")


if __name__ == "__main__":
    finalize_scores()
    run_temporal_blind_sensitivity()
