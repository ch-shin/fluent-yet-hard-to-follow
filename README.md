# Fluent Yet Hard to Follow

Companion repository for [*Why Are AI-Assisted ML Papers So Hard to Follow?*](https://ch-shin.github.io/blog/fluent-yet-hard-to-follow/)

## ICLR writing trends, 2018–2027

![Yearly mean scores for No Ramp-Up, Narrative Clutter, and Broken Flow, centered on the pooled 2018–2022 average.](assets/fig3_iclr_10yr_trajectories.png)

- **No Ramp-Up** captures fewer examples or cues for intuition, denser introductions, and more specialized terms early in the methods section.
- **Narrative Clutter** captures frequent numerical expressions, statistical parentheticals, and mentions of seeds or statistical tests.
- **Broken Flow** captures less word reuse between adjacent sentences and more distinct words in short passages.

Across 94,346 ICLR submissions, all three writing indices were above their 2018–2022 baseline by 2027.

## Quick start

**Install dependencies.** Create a Python 3.11 environment from the repository root.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

**Reproduce the figures.** Regenerate the plots from the included scores. The command writes PNG and PDF files to `figures/` and copies the original Figure 0 illustration.

```bash
python plot_figures.py
```

For a walkthrough, open the notebook and run all cells. [Reproduction notebook](notebooks/reproduce_figures.ipynb)

```bash
jupyter lab notebooks/reproduce_figures.ipynb
```

### Rerun the study

**Install the experiment dependencies.**

```bash
python -m pip install -r requirements-experiments.txt
```

**1. Collect the corpora.** Set `OPENREVIEW_USERNAME` and `OPENREVIEW_PASSWORD` for metadata queries. Set `HF_TOKEN` if your Hugging Face access requires one. This step downloads the source corpora, applies the format checks and length matching, and builds the comparison cohorts.

```bash
python run_pipeline.py collect
```

**2. Score the papers.** Compute the writing metrics and fit the three indices on the historical analysis corpus. Set `PAPER_SCORE_WORKERS` to control parallelism. The default is eight workers.

```bash
python run_pipeline.py score
```

**3. Run the drafting experiments.** Set `PORTKEY_API_KEY` for access to the study models. Set `PORTKEY_BASE_URL` if you use a configured gateway. The runner generates Method drafts under standard, generic, and targeted instructions, then scores them for fluency, fidelity, and writing patterns. [Drafting prompts](scripts/drafting_protocol.py)

```bash
python scripts/run_drafting_experiments.py --plan
python run_pipeline.py draft
```

The full run plans 580 model requests before retries or cache hits. For a smaller run, use `python run_pipeline.py draft --limit 1 --output /tmp/fluent-smoke`. The runner caches model responses in `data/cache/llm/` for resuming. Use `python run_pipeline.py <stage> --plan` to print the commands for a stage.

**Render figures from the rerun.** Export the newly computed scores to a separate directory and plot from that directory.

```bash
python scripts/export_figure_data.py data/eval_v2 --output figures/rerun-inputs
python plot_figures.py --data figures/rerun-inputs --output figures/rerun
```

## Data

The `data/` directory contains the saved scores for the historical corpus, comparison cohorts, Method rewrites, and prompting experiments. The two drafting tables use the same sequential passage IDs to preserve matching across conditions. [Data export script](scripts/export_figure_data.py)

The historical analysis uses extracted text from the OpenReview paper-text corpus. It retained 94,346 of 97,298 usable submissions after the recorded exclusions. The collection step reads the live datasets. To select a particular revision of the paper-text corpus, set `PAPER_TEXT_REVISION` and run in a fresh checkout so the saved intermediates use the same revision. [OpenReview paper-text corpus](https://huggingface.co/datasets/woog/open-text-detector-papers)

The comparison cohorts combine ICLR submissions and papers from SciSlopBench. FARS expert reviews provide the presentation ratings. [SciSlopBench](https://huggingface.co/datasets/yerim0210/Scientific_Slop) · [FARS reviews](https://huggingface.co/datasets/analemma-ai/fars-a-reviews)

The initial scoring pass retained placeholders such as `[CITE]` and `[MATH]` when present. Later No Ramp-Up passes stripped them. Fresh model responses can produce different results. The included scores are the inputs for the published figures.

## Project structure

```text
data/                             Saved figure inputs
metrics/                          Section parsing and writing metrics
notebooks/reproduce_figures.ipynb   Figure walkthrough
plot_figures.py                   Figure generation
run_pipeline.py                   Collection, scoring, and drafting entry point
scripts/                          Data collection, experiments, and score export
```

## How to cite

*Fluent Yet Hard to Follow: Figure reproduction materials for “Why Are AI-Assisted ML Papers So Hard to Follow?”* [GitHub repository](https://github.com/ch-shin/fluent-yet-hard-to-follow)
