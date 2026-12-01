"""Export the plotting inputs from the original study's data/eval_v2 folder."""

import argparse
import json
from pathlib import Path

import pandas as pd


DATA = Path(__file__).resolve().parents[1] / "data"
DIMENSIONS = ("no_ramp_up", "fluff_and_clutter", "broken_flow")
INDEX_COLUMNS = [f"uws_clm_{dimension}" for dimension in DIMENSIONS]
COHORT_METRICS = [
    "p1_intuition_def",
    "p1_lex_dens_intro",
    "p1_open_jargon_meth80",
    "p2_full_seed_p",
    "p2_narr_inline_paren",
    "p2_narr_num_dump",
    "p3_meth_inv_overlap",
    "p3_exp_inv_overlap",
    "p3_narr_mattr50",
]
SENSITIVITY_FIELDS = (
    "yearly_final_uws", "yearly_final_eq", "yearly_blind_eq", "yearly_blind_uws",
    "d27_final_uws", "d27_blind_eq", "d27_blind_uws",
)


def export(source: Path, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    cohorts = pd.read_parquet(
        source / "controlled_cohorts_final.parquet",
        columns=["cohort", *INDEX_COLUMNS, *COHORT_METRICS],
    )
    cohorts.to_parquet(output / "cohort_scores.parquet", index=False)
    historical = pd.read_parquet(
        source / "iclr_heldout_94k_final.parquet", columns=["year", *INDEX_COLUMNS],
    )
    historical.to_parquet(output / "historical_scores.parquet", index=False)

    rewrites = pd.read_csv(
        source / "controlled_method_paired_full.csv",
        usecols=["paper_id", "condition", "holistic_fluency", "m_open_burst80", "m_mattr50"],
    )
    prompts = pd.read_csv(
        source / "prompting_intervention_full.csv",
        usecols=["paper_id", "prompt_cond", "m_inv_overlap", "m_mattr50", "m_open_terms80"],
    )
    if set(rewrites["paper_id"]) != set(prompts["paper_id"]):
        raise ValueError("Expected the two experiments to use the same source papers.")
    # Preserve both matching across conditions and the order used by groupby.
    passage_ids = {key: i for i, key in enumerate(sorted(rewrites["paper_id"].unique()), start=1)}
    for filename, frame in [("rewrite_scores.csv", rewrites), ("prompting_scores.csv", prompts)]:
        frame = frame.rename(columns={"paper_id": "passage_id"})
        frame["passage_id"] = frame["passage_id"].map(passage_ids)
        frame.to_csv(output / filename, index=False)

    source_sensitivity = json.loads((source / "temporal_blind_sensitivity.json").read_text())
    comparison = {
        dim: {field: source_sensitivity["comparison"][dim][field] for field in SENSITIVITY_FIELDS}
        for dim in DIMENSIONS
    }
    (output / "historical_sensitivity.json").write_text(json.dumps(comparison, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Path to the study's data/eval_v2 folder")
    parser.add_argument("--output", type=Path, default=DATA)
    args = parser.parse_args()
    export(args.source, args.output)
