"""Fetch filtered ICLR paper texts from HuggingFace `woog/open-text-detector-papers`.

Avoids OpenReview's 26-PDF/hour `/pdf` rate limit by downloading each needed year's Parquet file into /tmp,
filtering to our target OpenReview forum IDs, saving compact filtered Parquet files under `data/raw/hf/`,
and immediately deleting the large temporary file.

Outputs
  data/raw/hf/human_clean.parquet     pre-2023 human_era_sample.jsonl (clean text, ICLR 2018-2022)
  data/raw/hf/dr2027_clean.parquet    ICLR 2027 desk-rejected (clean text)
  data/raw/hf/dr2027_direct.parquet   ICLR 2027 desk-rejected (page-delimited direct text for format checks)
  data/raw/hf/val2026_direct.parquet  ICLR 2026 desk-rejected (page-delimited direct text for validation)
  data/raw/hf/fetch_summary.json      exact coverage counts per set
"""
import json
import os
import tempfile
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import requests

from common import HUMAN_YEARS, RAW, hf_headers, paper_text_url, read_jsonl, retry

HF_DIR = RAW / "hf"


def download_and_filter(cfg: str, year: int, target_ids: set[str], columns: list[str]) -> pa.Table:
    url = paper_text_url(cfg, year)
    tmp_fd, tmp_name = tempfile.mkstemp(prefix=f"woog_{cfg}_{year}_", suffix=".parquet", dir="/tmp")
    os.close(tmp_fd)
    tmp_path = Path(tmp_name)
    try:
        def _dl():
            with requests.get(url, headers=hf_headers(), stream=True, timeout=120) as r:
                r.raise_for_status()
                with open(tmp_path, "wb") as f:
                    for chunk in r.iter_content(chunk_size=1 << 20):
                        if chunk:
                            f.write(chunk)

        retry(_dl, tries=4, wait=5)
        pf = pq.ParquetFile(tmp_path)
        id_arr = pa.array(sorted(target_ids))
        chunks = []
        for rg in range(pf.num_row_groups):
            t = pf.read_row_group(rg, columns=columns)
            mask = pc.is_in(t["openreview_id"], value_set=id_arr)
            sub = t.filter(mask)
            if sub.num_rows:
                chunks.append(sub)
        if not chunks:
            return pa.table({c: [] for c in columns})
        return pa.concat_tables(chunks)
    finally:
        tmp_path.unlink(missing_ok=True)


def dedupe_by_id(table: pa.Table) -> pa.Table:
    seen = set()
    keep = []
    for i, fid in enumerate(table["openreview_id"].to_pylist()):
        if fid not in seen:
            seen.add(fid)
            keep.append(i)
    return table.take(keep)


def fetch_job(name: str, cfg: str, years: list[int], target_ids: set[str], columns: list[str]) -> dict:
    out_path = HF_DIR / f"{name}.parquet"
    if out_path.exists():
        n = pq.ParquetFile(out_path).metadata.num_rows
        print(f"{name}: exists ({n}/{len(target_ids)} rows) -> {out_path}", flush=True)
        return {"target": len(target_ids), "matched": n, "path": str(out_path)}

    tables = []
    for yr in years:
        print(f"{name}: fetching {cfg}/iclr-{yr}.parquet ...", flush=True)
        t = download_and_filter(cfg, yr, target_ids, columns)
        print(f"  matched {t.num_rows} rows from {cfg}/iclr-{yr}", flush=True)
        if t.num_rows:
            tables.append(t)
    combined = dedupe_by_id(pa.concat_tables(tables)) if tables else pa.table({c: [] for c in columns})
    HF_DIR.mkdir(parents=True, exist_ok=True)
    pq.write_table(combined, out_path, compression="zstd")
    print(f"{name}: saved {combined.num_rows}/{len(target_ids)} rows ({out_path.stat().st_size / 1e6:.1f} MB)", flush=True)
    return {"target": len(target_ids), "matched": combined.num_rows, "path": str(out_path)}


def main():
    human_ids = {r["forum_id"] for r in read_jsonl(RAW / "human_era_sample.jsonl")}
    dr27_ids = {r["forum_id"] for r in read_jsonl(RAW / "iclr2027_desk_rejected_all.jsonl")}
    val26_ids = {r["forum_id"] for r in read_jsonl(RAW / "iclr2026_desk_rejected_all.jsonl")}

    clean_cols = ["openreview_id", "year", "pdf_sha256", "text", "cleanup_version", "stats_json"]
    direct_cols = ["openreview_id", "year", "pdf_sha256", "text", "method", "pages"]

    summary = {
        "source": "huggingface:woog/open-text-detector-papers",
        "human_clean": fetch_job("human_clean", "clean", HUMAN_YEARS, human_ids, clean_cols),
        "dr2027_clean": fetch_job("dr2027_clean", "clean", [2027], dr27_ids, clean_cols),
        "dr2027_direct": fetch_job("dr2027_direct", "direct", [2027], dr27_ids, direct_cols),
        "val2026_direct": fetch_job("val2026_direct", "direct", [2026], val26_ids, direct_cols),
    }
    (HF_DIR / "fetch_summary.json").write_text(json.dumps(summary, indent=2))
    print("summary written:", HF_DIR / "fetch_summary.json", flush=True)


if __name__ == "__main__":
    main()
