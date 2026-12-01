"""Draft Method passages with standard, generic, and targeted instructions."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import random
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from drafting_protocol import (
    FIDELITY_PROMPT, FIDELITY_SYSTEM, GENERIC_PROMPT, METHOD_DRAFT_PROMPT,
    METHOD_DRAFT_SYSTEM, MODELS, SPEC_PROMPT, SPEC_SYSTEM, TARGETED_PROMPT,
    note_term_coverage,
)
from finalize_scores import LOCKED
from metrics.clutter import compute_inline_paren_clutter, compute_prose_num_dump, compute_trivia_rate
from metrics.gemini_client import generate_json
from metrics.holistic import score_holistic
from metrics.passage_utils import WORD_RE, split_sentences
from metrics.ramp_up import compute_intuition_deficit, compute_lexical_density, compute_opening_concept_burst
from metrics.section_parser import compute_all_deterministic, compute_mattr, parse_paper_sections
from metrics.ws_indices import fit_uws_index


CORE = ("abstract", "introduction", "related_work", "method", "experiments")
REF_COLUMNS = {
    "m_intuition_def": "p1_intuition_def",
    "m_lex_dens": "p1_lex_dens_intro",
    "m_open_burst80": "p1_open_jargon_meth80",
    "m_seed_p": "p2_full_seed_p",
    "m_inline_paren": "p2_narr_inline_paren",
    "m_num_dump": "p2_narr_num_dump",
    "m_inv_overlap": "p3_meth_inv_overlap",
    "m_mattr50": "p3_narr_mattr50",
}
PROMPTS = {
    "standard": METHOD_DRAFT_PROMPT,
    "generic": GENERIC_PROMPT,
    "targeted": TARGETED_PROMPT,
}
OUTPUT_INDICES = {"no_ramp_up": "no_ramp_up", "fluff_and_clutter": "clutter", "broken_flow": "broken_flow"}


def select_passages(path: Path, limit: int) -> list[dict]:
    papers = pq.read_table(path, columns=["openreview_id", "title", "text"]).to_pylist()
    papers.sort(key=lambda paper: paper["openreview_id"])
    random.Random(2027).shuffle(papers)
    parsed = [(paper, parse_paper_sections(paper["text"], is_scislop=False)) for paper in papers]
    full = [(paper, sections) for paper, sections in parsed if all(key in sections for key in CORE)]
    selected = {paper["openreview_id"]: (paper, sections) for paper, sections in full[:20]}
    for paper, sections in parsed:
        if len(selected) == 40:
            break
        if "method" in sections:
            selected.setdefault(paper["openreview_id"], (paper, sections))
    if len(selected) < limit:
        raise ValueError(f"Found only {len(selected)} usable Method passages in {path}")
    return [
        {"paper_id": key, "title": selected[key][0]["title"], "human_orig": selected[key][1]["method"]}
        for key in sorted(selected)[:limit]
    ]


class PassageScorer:
    def __init__(self, reference: pd.DataFrame):
        self.means = reference[list(REF_COLUMNS.values())].mean()
        self.stds = reference[list(REF_COLUMNS.values())].std(ddof=1)
        self.weights = {}
        for key, columns in LOCKED.items():
            fit = fit_uws_index(reference, columns, name=key, method="gaussian_clm_triplet")
            weights = {column: weight for column, weight in fit.weights.items() if column in REF_COLUMNS.values()}
            if key == "broken_flow":
                normalizer = sum(weights.values())
                weights = {column: weight / normalizer for column, weight in weights.items()}
            self.weights[key] = weights

    def score(self, passage: str, notes: str) -> dict:
        sentences = split_sentences(passage)
        deterministic = compute_all_deterministic(passage, sentences)
        trivia = compute_trivia_rate(passage, sentences)
        opening = compute_opening_concept_burst(passage, n_toks=80)
        measures = {
            "word_count": len(WORD_RE.findall(passage)),
            "n_sentences": len(sentences),
            "note_term_cov": note_term_coverage(notes, passage),
            "m_intuition_def": compute_intuition_deficit(passage, ""),
            "m_lex_dens": compute_lexical_density(passage),
            "m_open_burst80": opening,
            "m_open_terms80": round(opening * 80, 2) if opening is not None else np.nan,
            "m_seed_p": trivia["trivia_stat_seed_per_100w"],
            "m_inline_paren": compute_inline_paren_clutter(passage),
            "m_num_dump": compute_prose_num_dump(passage),
            "m_inv_overlap": round(1 - deterministic["adj_lexical_overlap"], 4),
            "m_mattr50": compute_mattr(passage, window=50),
        }
        z = {
            ref_column: (measures[key] - self.means[ref_column]) / self.stds[ref_column]
            if measures[key] is not None else np.nan
            for key, ref_column in REF_COLUMNS.items()
        }
        for key, weights in self.weights.items():
            suffix = OUTPUT_INDICES[key]
            measures[f"idx_{suffix}"] = sum(weight * z[col] for col, weight in weights.items())
            measures[f"eq_{suffix}"] = np.nanmean([z[col] for col in weights])
        return measures


def as_object(result) -> dict:
    if isinstance(result, list) and result:
        result = result[0]
    if not isinstance(result, dict):
        raise ValueError("Expected a JSON object from the model")
    return result


def run_paper(paper: dict, scorer: PassageScorer) -> tuple[list[dict], list[dict], dict]:
    original = paper["human_orig"]
    result = as_object(generate_json(SPEC_PROMPT.format(passage=original), system=SPEC_SYSTEM, model="gemini-2.5-flash"))
    note_list = result["notes"]
    if not isinstance(note_list, list) or not note_list:
        raise ValueError(f"No technical notes returned for {paper['paper_id']}")
    notes = "\n".join(f"- {line}" for line in note_list)
    word_count = len(WORD_RE.findall(original))
    identity = {key: paper[key] for key in ("paper_id", "title")}
    original_scores = {**identity, **scorer.score(original, notes), **score_holistic(original)}
    paired = [{**original_scores, "condition": "human_orig"}]
    prompted = [{**original_scores, "prompt_cond": "human_orig", "model": "human"}]
    texts = {**paper, "notes": note_list, "target_words": word_count}
    for model_key, model, condition_key in MODELS:
        for condition, template in PROMPTS.items():
            draft_result = as_object(generate_json(
                template.format(target_words=word_count, notes=notes), system=METHOD_DRAFT_SYSTEM, model=model,
            ))
            draft = str(draft_result["draft"]).strip()
            if not draft:
                raise ValueError(f"Empty {condition} draft for {paper['paper_id']} from {model}")
            scores = {**identity, **scorer.score(draft, notes), **score_holistic(draft)}
            fidelity = as_object(generate_json(
                FIDELITY_PROMPT.format(notes=notes, passage=draft), system=FIDELITY_SYSTEM, model="gemini-3-flash-preview",
            ))
            if condition == "standard":
                paired.append({**scores, "condition": condition_key})
            prompted.append({
                **scores,
                "prompt_cond": condition,
                "model": model_key,
                "factual_fidelity": float(fidelity.get("factual_fidelity", np.nan)),
                "natural_clarity": float(fidelity.get("natural_clarity", np.nan)),
                "gaming_flag": bool(fidelity.get("gaming_flag", False)),
                "fidelity_note": str(fidelity.get("brief_note", "")),
            })
            texts[f"{condition}__{model_key}"] = draft
    return paired, prompted, texts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--passages", type=Path, default=ROOT / "data/raw/hf/human_omissions.parquet")
    parser.add_argument("--reference", type=Path, default=ROOT / "data/eval_v2/iclr_heldout_94k_final.parquet")
    parser.add_argument("--output", type=Path, default=ROOT / "data/eval_v2")
    parser.add_argument("--limit", type=int, default=20, help="Number of source passages to use (1–20)")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--plan", action="store_true", help="Print the model call count without making requests")
    args = parser.parse_args()
    if not 1 <= args.limit <= 20 or args.workers < 1:
        parser.error("--limit must be 1–20 and --workers must be positive")
    print(f"{args.limit} source passages, {9 * args.limit} drafts, and {29 * args.limit} model calls before retries or cache hits", flush=True)
    if args.plan:
        return

    papers = select_passages(args.passages, args.limit)
    reference = pd.read_parquet(args.reference, columns=list(REF_COLUMNS.values()) + ["p3_exp_inv_overlap"])
    scorer = PassageScorer(reference)
    args.output.mkdir(parents=True, exist_ok=True)
    paired_rows, prompting_rows, texts = [], [], []
    with ThreadPoolExecutor(args.workers) as executor:
        for index, (paired, prompted, record) in enumerate(executor.map(lambda paper: run_paper(paper, scorer), papers), 1):
            paired_rows.extend(paired)
            prompting_rows.extend(prompted)
            texts.append(record)
            print(f"Scored {index}/{len(papers)} passages", flush=True)
    pd.DataFrame(paired_rows).to_csv(args.output / "controlled_method_paired_full.csv", index=False)
    pd.DataFrame(prompting_rows).to_csv(args.output / "prompting_intervention_full.csv", index=False)
    (args.output / "prompting_intervention_texts.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in texts)
    )


if __name__ == "__main__":
    main()
