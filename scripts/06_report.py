"""Build the manifest (CSV + JSONL), length-distribution figures, and data/report.md."""
import csv
import json
from collections import Counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from common import DATA, FIG, GROUPS, RAW, read_jsonl

D, H = "iclr2027_desk_rejected_llm", "human_era_pre2023"


def rel(p):
    return str(p.relative_to(DATA.parent))


def stats(x):
    x = np.asarray(x, dtype=float)
    if len(x) == 0:
        return dict(n=0)
    return dict(n=len(x), mean=round(x.mean()), sd=round(x.std(ddof=1)) if len(x) > 1 else 0, median=round(np.median(x)),
                q25=round(np.percentile(x, 25)), q75=round(np.percentile(x, 75)), min=int(x.min()), max=int(x.max()))


def compare(a, b):
    if len(a) < 2 or len(b) < 2:
        return "n/a"
    ks = ks_2samp(a, b)
    smd = (np.mean(a) - np.mean(b)) / np.sqrt((np.var(a, ddof=1) + np.var(b, ddof=1)) / 2)
    return f"KS D = {ks.statistic:.3f} (p = {ks.pvalue:.3g}); standardized mean difference = {smd:.3f}"


def plot(df, name, title):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    bins = np.arange(0, df.word_count.max() + 500, 500)
    for g, lab in ((H, "pre-2023 (human-era proxy)"), (D, "ICLR 2027 desk-rejected (no format flag)")):
        x = np.sort(df[df.group == g].word_count.values)
        ax1.hist(x, bins=bins, alpha=0.5, label=f"{lab}, n={len(x)}", density=True)
        ax2.step(x, np.arange(1, len(x) + 1) / max(len(x), 1), where="post", label=lab)
    ax1.set_xlabel("main-body words"); ax1.set_ylabel("density"); ax1.legend(fontsize=8)
    ax2.set_xlabel("main-body words"); ax2.set_ylabel("ECDF")
    fig.suptitle(title)
    fig.tight_layout()
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / name, dpi=150)
    plt.close(fig)


def main():
    dr_all = read_jsonl(RAW / "iclr2027_desk_rejected_all.jsonl")
    dr_meta = {r["forum_id"]: r for r in dr_all}
    with open(RAW / "desk_reject_audit.csv") as f:
        audit = list(csv.DictReader(f))
    human_all = read_jsonl(RAW / "human_era_all.jsonl")
    human_meta = {r["forum_id"]: r for r in human_all}
    human_sample = read_jsonl(RAW / "human_era_sample.jsonl")
    ext = pd.read_csv(RAW / "extraction.csv")
    fc27 = pd.read_csv(RAW / "format_checks_iclr2027.csv")
    fc26_val_path = RAW / "format_check_validation.csv"
    fc26_val = pd.read_csv(fc26_val_path) if fc26_val_path.exists() else None
    matched = pd.read_csv(RAW / "matched_ids.csv")
    fails_path = RAW / "download_failures.csv"
    fails = pd.read_csv(fails_path) if fails_path.exists() else pd.DataFrame(columns=["set", "forum_id", "error"])
    excl = pd.read_csv(RAW / "human_era_exclusions.csv")
    match_meta = json.loads((DATA / "matching.json").read_text())

    unflagged_2027 = set(fc27[fc27["error"].isna() & (fc27["any_flag"] == 0)]["forum_id"])

    rows = []
    for r in matched.itertuples():
        if r.group == D:
            m = dr_meta[r.forum_id]
            extra = dict(title=m["title"], year=2027,
                         decision_or_status="Desk rejected (ICLR 2027; no public reason, no detectable format violation)",
                         desk_reject_comment=m["desk_reject_comment"],
                         format_check_status="unflagged")
        else:
            m = human_meta[r.forum_id]
            extra = dict(title=m["title"], year=m["year"], decision_or_status=m["decision"],
                         desk_reject_comment="", format_check_status="")
        local_pdf = GROUPS[r.group] / "pdf" / f"{r.forum_id}.pdf"
        rows.append(dict(forum_id=r.forum_id, group=r.group, **extra, word_count=r.word_count, length_bin=r.length_bin,
                         openreview_url=f"https://openreview.net/forum?id={r.forum_id}",
                         pdf_url=f"https://openreview.net/pdf?id={r.forum_id}",
                         pdf_path=rel(local_pdf) if local_pdf.exists() else "",
                         text_path=rel(GROUPS[r.group] / "text" / f"{r.forum_id}.txt")))
    man = pd.DataFrame(rows)
    man.to_csv(DATA / "manifest.csv", index=False)
    with open(DATA / "manifest.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    ok = ext[(ext.status == "ok") & ((ext.group == H) | ext.forum_id.isin(unflagged_2027))]
    plot(ok, "length_before_matching.png", "Main-body length, eligible papers (before matching)")
    plot(man, "length_after_matching.png", "Main-body length, matched corpus")

    labels = Counter(r["label"] or "unlabelled" for r in audit)
    n_llm = labels.get("llm_explicit", 0)
    ext_counts = ext.groupby(["group", "status"]).size().unstack(fill_value=0)
    yrs = man[man.group == H].year.value_counts().sort_index()
    decs = man[man.group == H].decision_or_status.value_counts()

    fc27_ok = fc27[fc27["error"].isna()]
    fc27_err = int(fc27["error"].notna().sum())
    fc_rows = []
    for col in ("page_limit", "template", "anonymity", "margins", "any_flag"):
        vals = pd.to_numeric(fc27_ok[col], errors="coerce").dropna()
        fc_rows.append({
            "check": col,
            "checked": len(vals),
            "flagged": int(vals.sum()) if len(vals) else "n/a",
            "rate": round(float(vals.mean()), 3) if len(vals) else "n/a",
        })
    fc_summary = pd.DataFrame(fc_rows)
    val_section = (
        "\nValidation of format checks on ICLR 2026 (whose desk-rejection reasons are public; note that `woog` "
        "scraped post-rebuttal ICLR 2026 PDFs where 10 main-body pages were permitted during rebuttal, which "
        "inflates the 9-page `page_limit` flag rate on post-review `fabricated_refs` desk rejections):\n\n"
        + fc26_val.astype(object).fillna("n/a").to_markdown(index=False)
        + "\n"
        if fc26_val is not None and len(fc26_val) > 0
        else "\n*(ICLR 2026 validation table not yet generated.)*\n"
    )
    hf_sum_path = RAW / "hf" / "fetch_summary.json"
    if hf_sum_path.exists():
        hs = json.loads(hf_sum_path.read_text())
        source_note = (
            f"Text source: `{hs['source']}` (avoiding OpenReview's 26-PDF/hour `/pdf` rate limit) — "
            f"matched {hs['dr2027_clean']['matched']}/{hs['dr2027_clean']['target']} ICLR 2027 desk-rejected, "
            f"{hs['val2026_direct']['matched']}/{hs['val2026_direct']['target']} ICLR 2026 validation, and "
            f"{hs['human_clean']['matched']}/{hs['human_clean']['target']} pre-2023 human-era sample papers."
        )
    else:
        source_note = "Text source: local PDFs downloaded via OpenReview API."
    fail_col = "set" if "set" in fails.columns else "group"
    fail_str = ", ".join(f"{g}: {n}" for g, n in fails[fail_col].value_counts().items()) if len(fails) else "none"

    md = f"""# ICLR length-matched corpus — collection report

Generated by `scripts/06_report.py`. Seed {match_meta['seed']}.

> **Caveats.** "Pre-2023" (ICLR 2018–2022) is a *proxy* for predominantly human writing. "ICLR 2027 desk-rejected"
> is an OpenReview **status label, not verified LLM authorship**. ICLR 2027 does **not** publish individual
> desk-rejection comments on OpenReview (`0 / {len(dr_all)}` public comments). Rather than fabricating reasons,
> `scripts/04b_format_checks.py` records observable formatting violations (`page_limit`, `template`, `anonymity`,
> and `margins` when PDFs are available) and retains only unflagged papers as *"desk-rejected, no detectable format violation"*.

## 1. Availability of ICLR 2027 LLM-reason desk rejections (requirement 5)

- Publicly listed ICLR 2027 desk-rejected submissions (venueid `ICLR.cc/2027/Conference/Desk_Rejected_Submission`, retrieved): **{len(dr_all)}**
- Audit labels of the public desk-rejection comment:

| label | count |
|---|---:|
""" + "\n".join(f"| {k} | {v} |" for k, v in labels.most_common()) + f"""

**{n_llm} papers** have a public desk-rejection comment explicitly citing LLM/AI generation
(ICLR 2027 does not expose desk-rejection reasons publicly).

### Observable format screening (`scripts/04b_format_checks.py`)

Checked **{len(fc27)}** ICLR 2027 desk-rejected papers ({fc27_err} check errors; **{len(unflagged_2027)}** unflagged):

{fc_summary.to_markdown(index=False)}
{val_section}
## 2. Pre-2023 pool

{excl.drop(columns='duplicates_dropped_total').to_markdown(index=False)}

Duplicates dropped (forum id / normalized title, incl. vs 2027 set): {int(excl.duplicates_dropped_total.iloc[0])}.
Eligible pool: {len(human_all)}; seeded random download sample: {len(human_sample)}.

## 3. Text source and extraction

{source_note}

PDF download failures (where applicable): {len(fails)} ({fail_str}).

Extraction status (only `ok` is eligible; for ICLR 2027, papers must also pass format screening with `any_flag == 0`;
`no_backmatter_heading` = no References/Appendix heading found, so body boundary unverifiable; `too_short` = < 1000 words;
`no_text_layer` = scanned/empty):

{ext_counts.to_markdown()}

Word counting: tokens matching `[A-Za-z0-9]+(?:['’-][A-Za-z0-9]+)*` in the text from the Abstract heading up to the
first References/Bibliography/Acknowledgments/Appendix/Ethics/Reproducibility/LLM-usage heading, after removing
running headers, page and margin line numbers. Figure/table captions and inline math remain in the text.

## 4. Length matching

Method: {match_meta['method']}; bin width {match_meta['bin_width_words']} words; target {match_meta['target_per_group']} per group.
Desk-rejected filter: {match_meta.get('desk_rejected_filter', 'none')}.
Eligible: desk-rejected {match_meta['eligible_desk_rejected']}, human-era {match_meta['eligible_human']}.
**Achieved: {match_meta['achieved_per_group']} per group.**

| group | stage | n | mean | sd | median | q25 | q75 | min | max |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
""" + "\n".join(
        f"| {g} | {stage} | " + " | ".join(str(s.get(k, '')) for k in ('n', 'mean', 'sd', 'median', 'q25', 'q75', 'min', 'max')) + " |"
        for stage, df in (("before", ok), ("after", man)) for g in (D, H)
        for s in [stats(df[df.group == g].word_count)]
    ) + f"""

- Before matching: {compare(ok[ok.group == D].word_count, ok[ok.group == H].word_count)}
- After matching: {compare(man[man.group == D].word_count, man[man.group == H].word_count)}

![before](figures/length_before_matching.png)
![after](figures/length_after_matching.png)

Per-bin allocation:

{pd.DataFrame(match_meta['per_bin']).to_markdown(index=False)}

## 5. Matched human-era composition

Years: {', '.join(f'{y}: {n}' for y, n in yrs.items())}.
Decisions: {', '.join(f'{d}: {n}' for d, n in decs.items())}.

## 6. Files

- `data/manifest.csv`, `data/manifest.jsonl` — matched corpus metadata and local paths
- `data/{{llm-heavy,human-written}}/{{pdf,text}}/<forum_id>.*` — PDFs and extracted main-body text
- `data/raw/` — full metadata dumps, desk-rejection audit, format checks, extraction log, failures
- `data/matching.json` — matching parameters and per-bin counts
"""
    (DATA / "report.md").write_text(md)
    print(f"manifest rows: {len(man)}; report written")


if __name__ == "__main__":
    main()
