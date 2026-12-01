# Fluent Yet Hard to Follow

Companion repository for [*Why Are AI-Assisted ML Papers So Hard to Follow?*](https://ch-shin.github.io/blog/fluent-yet-hard-to-follow/)

## ICLR writing trends, 2018–2027

![Yearly mean scores for No Ramp-Up, Narrative Clutter, and Broken Flow, centered on the pooled 2018–2022 average.](assets/fig3_iclr_10yr_trajectories.png)

![Historical trends under alternative definitions of the three writing indices. Shaded bands show the middle half of individual paper scores.](assets/fig_s2_temporal_robustness.png)

Across 94,346 ICLR submissions, all three indices were above their 2018–2022 baseline by 2027. The direction held under alternative index definitions, with Narrative Clutter showing the greatest sensitivity.

## Reproduce the figures

Use Python 3.11. From the repository root, create an environment and open the notebook.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
jupyter lab notebooks/reproduce_figures.ipynb
```

Run all cells to render Figures 1–4 and S1–S4 as PNG and PDF files in `figures/`. The same run copies the original Figure 0 illustration. The notebook explains the unit of analysis, comparisons, confidence intervals, and historical baseline. It starts from saved measurements and uses no API calls. [Reproduction notebook](notebooks/reproduce_figures.ipynb)

For a command-line build, run `python plot_figures.py`. Use `--output /path/to/figures` to choose a destination.

## Figure inputs

| File | Unit of observation | Figures |
| --- | --- | --- |
| `cohort_scores.parquet` | Writing metrics and fitted index scores for 1,464 papers in five collections | 1, S1–S3 |
| `rewrite_scores.csv` | Saved metrics for 20 original Method passages and their three model drafts | 2 |
| `historical_scores.parquet` | Conference year and fitted index scores for 94,346 ICLR submissions | 3, S4 |
| `prompting_scores.csv` | Saved metrics for 20 original Method passages and their drafts under three prompt conditions | 4 |
| `historical_sensitivity.json` | Yearly means and 2027 effect sizes for alternative index specifications | S4 |

The tables contain scores and grouping variables. The rewrite and prompting tables use the same sequential passage IDs to preserve matching across conditions. The export script records how these tables were derived from the study's saved results. [Data export script](scripts/export_figure_data.py)

## Collect data and run the experiments

The figure notebook uses the included scores. The study pipeline can also rebuild the inputs from the source corpora and rerun the controlled drafting and prompting experiments.

```bash
python -m pip install -r requirements-experiments.txt
python run_pipeline.py collect
python run_pipeline.py score
python scripts/run_drafting_experiments.py --plan
python run_pipeline.py draft
```

| Stage | Work performed | Requirements |
| --- | --- | --- |
| `collect` | Fetches OpenReview metadata and extracted text, applies the recorded format checks and length matching, builds the seeded year-stratified development sample, and fetches the SciSlopBench cohorts and FARS reviews. | `OPENREVIEW_USERNAME` and `OPENREVIEW_PASSWORD` for the metadata queries, network access, and disk space for the corpora. Set `HF_TOKEN` if required by Hugging Face. |
| `score` | Scores the archival papers and five comparison cohorts, fits the indices on the analysis corpus after the recorded exclusions, and reruns the historical sensitivity analysis. | The collected corpora. Use `PAPER_SCORE_WORKERS` to adjust the number of scoring workers, which defaults to 8. |
| `draft` | Selects the 20 Method passages, extracts technical notes, drafts with the three original models under each instruction, and evaluates fluency, fidelity, and the writing metrics. The standard drafts also form the human-versus-LLM paired comparison. | The collected passages, archival reference scores, and `PORTKEY_API_KEY` with access to the models used in the study. Use `PORTKEY_BASE_URL` for a configured Portkey gateway. |

Use `python run_pipeline.py <stage> --plan` to list the commands without executing them. The full drafting run plans 580 model requests before retries or cache hits. Use `python run_pipeline.py draft --limit 1 --output /tmp/fluent-smoke` for a smaller paid run. Model responses are cached locally in `data/cache/llm/` so completed requests can be reused when resuming. [Drafting prompts](scripts/drafting_protocol.py)

The scoring stages reproduce the parsing settings used for each group of measurements. The initial pass retained source placeholders such as `[CITE]` and `[MATH]` when present. The later No Ramp-Up passes stripped them.

The collection code reads the live datasets. Use `PAPER_TEXT_REVISION` to select a particular revision of the [OpenReview paper-text corpus](https://huggingface.co/datasets/woog/open-text-detector-papers). The archived analysis used 97,298 usable papers and retained 94,346 after exclusions. The archival scoring step checks that exclusion count. Use a fresh checkout when changing corpus revisions so saved inputs and scoring checkpoints belong to the same run. Fresh model responses can produce different results. For the published figures, use the supplied score snapshots. [SciSlopBench](https://huggingface.co/datasets/yerim0210/Scientific_Slop) · [FARS reviews](https://huggingface.co/datasets/analemma-ai/fars-a-reviews)

To render figures from a completed rerun, export its scores to a separate directory and pass that directory to the plotting command.

```bash
python scripts/export_figure_data.py data/eval_v2 --output figures/rerun-inputs
python plot_figures.py --data figures/rerun-inputs --output figures/rerun
```

## How to cite

*Fluent Yet Hard to Follow: Figure reproduction materials for “Why Are AI-Assisted ML Papers So Hard to Follow?”* [GitHub repository](https://github.com/ch-shin/fluent-yet-hard-to-follow)
