"""Length matching by coarsened exact matching on main-body word count.

For ICLR 2027 desk-rejected papers (whose reasons are not public), papers flagged by scripts/04b_format_checks.py
for PDF-observable formatting violations (or check errors) are excluded before matching.

Word counts are binned (BIN_WIDTH words). In each bin k, n_k = min(#desk-rejected_k, #human_k) papers are drawn
at random (seed SEED) from each group, so both groups have identical per-bin counts. If the total exceeds TARGET,
per-bin counts are reduced proportionally (largest remainder) to TARGET per group.
Outputs data/matching.json and data/raw/matched_ids.csv.
"""
import csv
import json
import math
import random
from collections import defaultdict

from common import DATA, RAW, SEED

BIN_WIDTH = 500
TARGET = 500
D, H = "iclr2027_desk_rejected_llm", "human_era_pre2023"


def allocate(caps, target):
    """Largest-remainder reduction of per-bin caps to sum to target."""
    total = sum(caps.values())
    if total <= target:
        return dict(caps)
    quotas = {k: c * target / total for k, c in caps.items()}
    alloc = {k: math.floor(q) for k, q in quotas.items()}
    for k in sorted(quotas, key=lambda k: (-(quotas[k] - alloc[k]), k))[: target - sum(alloc.values())]:
        alloc[k] += 1
    return alloc


def main():
    fc_path = RAW / "format_checks_iclr2027.csv"
    if not fc_path.exists():
        raise SystemExit(f"Missing {fc_path}; run scripts/04b_format_checks.py first.")
    with open(fc_path) as f:
        fc_rows = list(csv.DictReader(f))
    unflagged_2027 = {r["forum_id"] for r in fc_rows if not r.get("error") and str(r.get("any_flag")) == "0"}

    with open(RAW / "extraction.csv") as f:
        ok = [r for r in csv.DictReader(f) if r["status"] == "ok"]

    by_bin = {D: defaultdict(list), H: defaultdict(list)}
    n_dr_ok_before_filter = 0
    n_dr_excluded_format = 0
    for r in sorted(ok, key=lambda r: r["forum_id"]):
        if r["group"] == D:
            n_dr_ok_before_filter += 1
            if r["forum_id"] not in unflagged_2027:
                n_dr_excluded_format += 1
                continue
        by_bin[r["group"]][int(r["word_count"]) // BIN_WIDTH].append(r)

    bins = sorted(set(by_bin[D]) | set(by_bin[H]))
    caps = {b: min(len(by_bin[D][b]), len(by_bin[H][b])) for b in bins}
    alloc = allocate(caps, TARGET)

    rng = random.Random(SEED)
    chosen, per_bin = [], []
    for b in bins:
        for g in (D, H):
            for r in rng.sample(by_bin[g][b], alloc[b]):
                chosen.append({"group": g, "forum_id": r["forum_id"], "word_count": int(r["word_count"]),
                               "length_bin": f"{b * BIN_WIDTH}-{(b + 1) * BIN_WIDTH - 1}"})
        per_bin.append({"bin": f"{b * BIN_WIDTH}-{(b + 1) * BIN_WIDTH - 1}", "available_desk_rejected": len(by_bin[D][b]),
                        "available_human": len(by_bin[H][b]), "selected_per_group": alloc[b]})

    n = sum(alloc.values())
    meta = {
        "method": "coarsened exact matching on main-body word count; random sampling within bins",
        "desk_rejected_filter": "format_checks_iclr2027.csv: any_flag == 0 and no error",
        "bin_width_words": BIN_WIDTH, "seed": SEED, "target_per_group": TARGET, "achieved_per_group": n,
        "format_checked_desk_rejected": len(fc_rows),
        "format_unflagged_desk_rejected": len(unflagged_2027),
        "extracted_ok_desk_rejected_before_format_filter": n_dr_ok_before_filter,
        "excluded_desk_rejected_format_flagged_or_unchecked": n_dr_excluded_format,
        "eligible_desk_rejected": sum(map(len, by_bin[D].values())), "eligible_human": sum(map(len, by_bin[H].values())),
        "per_bin": per_bin,
    }
    (DATA / "matching.json").write_text(json.dumps(meta, indent=2))
    with open(RAW / "matched_ids.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["group", "forum_id", "word_count", "length_bin"])
        w.writeheader()
        w.writerows(chosen)
    print(f"matched {n} per group (eligible: D={meta['eligible_desk_rejected']} "
          f"[excluded {n_dr_excluded_format} format-flagged], H={meta['eligible_human']})")


if __name__ == "__main__":
    main()
