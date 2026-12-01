"""Fetch ICLR 2026 desk-rejected submissions with their public desk-rejection comments.

ICLR 2026 (unlike 2027) publishes desk-rejection reasons, so it serves as a labelled set for validating the PDF-based
format-violation checks (scripts/04b_format_checks.py) that are applied to ICLR 2027.
Output: data/raw/iclr2026_desk_rejected_all.jsonl
"""
from common import RAW, client_v2, retry, val, write_jsonl


def main():
    client = client_v2()
    notes = retry(client.get_all_notes, content={"venueid": "ICLR.cc/2026/Conference/Desk_Rejected_Submission"}, details="directReplies")
    rows = []
    for n in notes:
        reply = next((r for r in n.details.get("directReplies", []) or []
                      if any(i.endswith("/-/Desk_Rejection") for i in r.get("invitations", []))), None)
        rows.append({
            "forum_id": n.forum, "number": n.number, "title": val(n.content, "title"), "pdf": val(n.content, "pdf"),
            "desk_reject_comment": val(reply["content"], "desk_reject_comments") if reply else "",
        })
    write_jsonl(RAW / "iclr2026_desk_rejected_all.jsonl", rows)
    print(f"ICLR 2026 desk-rejected: {len(rows)}; with public comment: {sum(bool(r['desk_reject_comment']) for r in rows)}")


if __name__ == "__main__":
    main()
