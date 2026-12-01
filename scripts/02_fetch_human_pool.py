"""Fetch ICLR 2018-2022 submissions with final decisions and draw a seeded random download pool.

Withdrawn, desk-rejected, and decision-less submissions are excluded (their status cannot be verified as a
completed review). Duplicates by forum id or normalized title (within the pool and vs. the 2027 set) are dropped.

Outputs
  data/raw/human_era_all.jsonl          every eligible pre-2023 submission
  data/raw/human_era_exclusions.csv     per-year exclusion counts
  data/raw/human_era_sample.jsonl       seeded random oversample to download (POOL_SIZE)
"""
import csv
import random

from common import HUMAN_YEARS, RAW, SEED, client_v1, normalize_title, read_jsonl, retry, val, write_jsonl

POOL_SIZE = 2500


def decision_of(note):
    for r in (note.details or {}).get("directReplies", []) or []:
        inv = r.get("invitation", "") or ""
        if inv.endswith("Decision"):  # Decision (2020+) / Acceptance_Decision (2018)
            return val(r.get("content", {}), "decision")
        if inv.endswith("Meta_Review"):  # ICLR 2019 records the final decision as the meta-review recommendation
            rec = val(r.get("content", {}), "recommendation")
            if rec:
                return rec
    return None


def main():
    client = client_v1()
    rows, excl = [], []
    for yr in HUMAN_YEARS:
        notes = retry(client.get_all_notes, invitation=f"ICLR.cc/{yr}/Conference/-/Blind_Submission", details="directReplies")
        counts = {"year": yr, "retrieved": len(notes), "withdrawn_or_desk_rejected": 0, "no_decision": 0, "no_pdf": 0, "kept": 0}
        for n in notes:
            venue = (val(n.content, "venue") or "") + " " + (val(n.content, "venueid") or "")
            dec = decision_of(n)
            if any(s in venue.lower() for s in ("withdraw", "desk")) or (dec and "desk" in dec.lower()):
                counts["withdrawn_or_desk_rejected"] += 1
                continue
            if not dec:
                counts["no_decision"] += 1
                continue
            if not val(n.content, "pdf"):
                counts["no_pdf"] += 1
                continue
            counts["kept"] += 1
            rows.append({
                "forum_id": n.forum,
                "title": val(n.content, "title"),
                "year": yr,
                "decision": dec,
                "venue": val(n.content, "venue"),
                "pdf": val(n.content, "pdf"),
                "cdate": n.cdate,
            })
        excl.append(counts)
        print(counts)

    # Deduplicate by forum id and normalized title, including against the 2027 desk-rejected set.
    seen_titles = set()
    dr_path = RAW / "iclr2027_desk_rejected_all.jsonl"
    if dr_path.exists():
        seen_titles = {normalize_title(r["title"]) for r in read_jsonl(dr_path)}
    seen_ids, deduped, n_dup = set(), [], 0
    for r in sorted(rows, key=lambda r: (r["year"], r["forum_id"])):
        t = normalize_title(r["title"])
        if r["forum_id"] in seen_ids or t in seen_titles:
            n_dup += 1
            continue
        seen_ids.add(r["forum_id"])
        seen_titles.add(t)
        deduped.append(r)
    print(f"eligible: {len(rows)}; duplicates dropped: {n_dup}; pool: {len(deduped)}")

    write_jsonl(RAW / "human_era_all.jsonl", deduped)
    with open(RAW / "human_era_exclusions.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(excl[0]) + ["duplicates_dropped_total"])
        w.writeheader()
        for c in excl:
            w.writerow({**c, "duplicates_dropped_total": n_dup})

    sample = random.Random(SEED).sample(deduped, min(POOL_SIZE, len(deduped)))
    write_jsonl(RAW / "human_era_sample.jsonl", sample)
    print(f"download sample: {len(sample)}")


if __name__ == "__main__":
    main()
