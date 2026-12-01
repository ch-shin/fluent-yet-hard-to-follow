"""Fetch figure/table/math-stripped ICLR texts from `woog/open-text-detector-papers` (`omissions/`).

Caches each year's `omissions/iclr-{year}.parquet` for reuse during scoring.

Outputs (under data/raw/hf/):
  human_omissions.parquet             500 matched pre-2023 human ICLR papers (from data/manifest.csv)
  dr2027_omissions.parquet            500 matched unflagged ICLR 2027 desk-rejected papers (from data/manifest.csv)
  temporal_iclr_2018_2027.parquet     seeded random sample of 200 papers/year across ICLR 2018-2027 (2,000 papers)
  omissions_fetch_summary.json        exact coverage counts
"""
import json
import random

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from common import DATA, HUMAN_YEARS, RAW, SEED, fetch_omissions

HF_DIR = RAW / "hf"
ALL_YEARS = list(range(2018, 2028))
TEMPORAL_PER_YEAR = 200
COLS = ["openreview_id", "title", "year", "text", "chars_clean", "chars_after", "omission_counts_json"]



def filter_table(pf: pq.ParquetFile, target_ids: set[str]) -> pa.Table:
    id_arr = pa.array(sorted(target_ids))
    chunks = []
    for rg in range(pf.num_row_groups):
        t = pf.read_row_group(rg, columns=COLS)
        sub = t.filter(pc.is_in(t["openreview_id"], value_set=id_arr))
        if sub.num_rows:
            chunks.append(sub)
    return pa.concat_tables(chunks) if chunks else pa.table({c: [] for c in COLS})


def sample_year_table(pf: pq.ParquetFile, year: int, k: int) -> pa.Table:
    all_ids = pf.read(columns=["openreview_id"])["openreview_id"].to_pylist()
    uniq = sorted(set(all_ids))
    rng = random.Random(SEED + year)
    chosen = set(rng.sample(uniq, min(k, len(uniq))))
    return filter_table(pf, chosen)


def dedupe(t: pa.Table) -> pa.Table:
    seen, keep = set(), []
    for i, fid in enumerate(t["openreview_id"].to_pylist()):
        if fid not in seen:
            seen.add(fid)
            keep.append(i)
    return t.take(keep) if keep else t


def main():
    HF_DIR.mkdir(parents=True, exist_ok=True)
    out_hum = HF_DIR / "human_omissions.parquet"
    out_dr = HF_DIR / "dr2027_omissions.parquet"
    out_tmp = HF_DIR / "temporal_iclr_2018_2027.parquet"
    if out_hum.exists() and out_dr.exists() and out_tmp.exists():
        print("All omissions parquets already exist; skipping download.")
        return

    man = pd.read_csv(DATA / "manifest.csv")
    hum_ids = set(man[man["group"] == "human_era_pre2023"]["forum_id"])
    dr_ids = set(man[man["group"] == "iclr2027_desk_rejected_llm"]["forum_id"])

    hum_tables, dr_tables, tmp_tables = [], [], []
    per_year_counts = {}
    for yr in ALL_YEARS:
        print(f"Fetching omissions/iclr-{yr}.parquet ...", flush=True)
        archive = fetch_omissions(yr)
        pf = pq.ParquetFile(archive)
        if yr in HUMAN_YEARS:
            ht = filter_table(pf, hum_ids)
            if ht.num_rows:
                hum_tables.append(ht)
            print(f"  human matched: {ht.num_rows}", flush=True)
        if yr == 2027:
            dt = filter_table(pf, dr_ids)
            if dt.num_rows:
                dr_tables.append(dt)
            print(f"  dr2027 matched: {dt.num_rows}", flush=True)
        st = sample_year_table(pf, yr, TEMPORAL_PER_YEAR)
        tmp_tables.append(st)
        per_year_counts[str(yr)] = st.num_rows
        print(f"  temporal sampled: {st.num_rows} (total year rows={pf.metadata.num_rows})", flush=True)

    hum_all = dedupe(pa.concat_tables(hum_tables, promote_options="default"))
    dr_all = dedupe(pa.concat_tables(dr_tables, promote_options="default"))
    tmp_all = pa.concat_tables(tmp_tables, promote_options="default")

    pq.write_table(hum_all, out_hum, compression="zstd")
    pq.write_table(dr_all, out_dr, compression="zstd")
    pq.write_table(tmp_all, out_tmp, compression="zstd")

    summary = {
        "source": "huggingface:woog/open-text-detector-papers (omissions)",
        "human_matched": hum_all.num_rows,
        "dr2027_matched": dr_all.num_rows,
        "temporal_total": tmp_all.num_rows,
        "temporal_per_year": per_year_counts,
    }
    (HF_DIR / "omissions_fetch_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
