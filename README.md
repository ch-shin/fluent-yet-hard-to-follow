# Fluent Yet Hard to Follow

This repository accompanies *Why Are AI-Assisted ML Papers So Hard to Follow?* It contains the data and code for regenerating figures on three writing patterns in machine-learning papers. The post calls these patterns No Ramp-Up, Narrative Clutter, and Broken Flow.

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

## How to cite

*Fluent Yet Hard to Follow: Figure reproduction materials for “Why Are AI-Assisted ML Papers So Hard to Follow?”* [GitHub repository](https://github.com/ch-shin/fluent-yet-hard-to-follow)
