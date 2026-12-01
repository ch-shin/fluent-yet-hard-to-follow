"""Run the data collection, paper scoring, or controlled drafting stage."""

import argparse
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
STAGES = {
    "collect": [
        ("01_fetch_desk_rejected.py",),
        ("01b_fetch_iclr2026_validation.py",),
        ("02_fetch_human_pool.py",),
        ("03b_fetch_hf_texts.py",),
        ("04_extract_text.py", "--source", "hf"),
        ("04b_format_checks.py", "--source", "hf"),
        ("05_match.py",),
        ("06_report.py",),
        ("07_fetch_provenance_corpus.py",),
        ("11_fetch_omissions_and_temporal.py",),
    ],
    "score": [
        ("25_eval_all_97k_v2.py",),
        ("27_add_p1_v3_to_97k.py",),
        ("31_eval_p1_opt3_97k.py",),
        ("finalize_scores.py",),
    ],
    "draft": [("run_drafting_experiments.py",)],
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("--plan", action="store_true", help="Print planned commands without running them")
    args, extra = parser.parse_known_args()
    if extra and args.stage != "draft":
        parser.error("Additional options are supported only for the draft stage")
    for script, *options in STAGES[args.stage]:
        command = [sys.executable, f"scripts/{script}", *options, *extra]
        print(shlex.join(command), flush=True)
        if not args.plan:
            subprocess.run(command, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
