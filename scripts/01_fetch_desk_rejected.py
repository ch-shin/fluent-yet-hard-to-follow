"""Fetch all public ICLR 2027 desk-rejected submissions and their desk-rejection comments.

Outputs
  data/raw/iclr2027_desk_rejected_all.jsonl  every desk-rejected forum with the verbatim desk-rejection note
  data/raw/desk_reject_audit.csv             regex screen + `label` column filled by manual audit

Existing labels in desk_reject_audit.csv are preserved on re-runs, so the manual audit is never overwritten.
"""
import csv
import re

from common import DESK_REJECTED_VENUEID, RAW, client_v2, retry, val, write_jsonl

# Screen only; every hit is read by a human before being labelled llm_explicit.
LLM_RE = re.compile(
    r"\bLLMs?\b|large[- ]language[- ]models?|language[- ]models?|\bAI[- ](?:generated|written|authored|produced)"
    r"|generated (?:by|with|using) (?:an? )?(?:AI|LLM|language model|generative)|machine[- ]generated"
    r"|generative AI|\bGPT|ChatGPT|\bClaude\b|\bGemini\b|automatically generated|AI tools?|AI assistan",
    re.I,
)
HALLUC_RE = re.compile(r"hallucinat|fabricat|non-?existent (?:reference|citation)|fake (?:reference|citation)", re.I)
LABELS = {"llm_explicit", "hallucinated_refs_only", "other", "no_public_reason"}


def desk_rejection_reply(note):
    for r in (note.details or {}).get("directReplies", []) or []:
        if any(inv.endswith("/-/Desk_Rejection") for inv in r.get("invitations", [])):
            return r
    return None


def main():
    client = client_v2()
    notes = retry(client.get_all_notes, content={"venueid": DESK_REJECTED_VENUEID}, details="directReplies")
    print(f"desk-rejected submissions returned: {len(notes)}")

    rows = []
    for n in notes:
        reply = desk_rejection_reply(n)
        rc = {k: val(reply["content"], k) for k in reply["content"]} if reply else {}
        comment = rc.get("desk_reject_comments") or rc.get("comment") or rc.get("desk_rejection_comments") or ""
        rows.append({
            "forum_id": n.forum,
            "number": n.number,
            "title": val(n.content, "title"),
            "venue": val(n.content, "venue"),
            "venueid": val(n.content, "venueid"),
            "pdf": val(n.content, "pdf"),
            "primary_area": val(n.content, "primary_area"),
            "cdate": n.cdate,
            "mdate": n.mdate,
            "desk_rejection_note_id": reply["id"] if reply else None,
            "desk_rejection_content": rc,
            "desk_reject_comment": comment,
        })
    write_jsonl(RAW / "iclr2027_desk_rejected_all.jsonl", rows)

    audit_path = RAW / "desk_reject_audit.csv"
    old = {}
    if audit_path.exists():
        with open(audit_path) as f:
            old = {r["forum_id"]: r for r in csv.DictReader(f)}

    with open(audit_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["forum_id", "title", "llm_regex_hit", "halluc_regex_hit", "label", "audit_note", "comment"])
        w.writeheader()
        for r in sorted(rows, key=lambda r: r["number"] or 0):
            c = r["desk_reject_comment"]
            prev = old.get(r["forum_id"], {})
            label = prev.get("label", "")
            if not label and not c.strip():
                label = "no_public_reason"
            w.writerow({
                "forum_id": r["forum_id"],
                "title": r["title"],
                "llm_regex_hit": int(bool(LLM_RE.search(c))),
                "halluc_regex_hit": int(bool(HALLUC_RE.search(c))),
                "label": label,
                "audit_note": prev.get("audit_note", ""),
                "comment": c,
            })
    n_llm = sum(bool(LLM_RE.search(r["desk_reject_comment"])) for r in rows)
    n_empty = sum(not r["desk_reject_comment"].strip() for r in rows)
    print(f"LLM regex hits: {n_llm}; no public comment: {n_empty}; audit file: {audit_path}")


if __name__ == "__main__":
    main()
