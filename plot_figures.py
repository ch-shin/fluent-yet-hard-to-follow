"""Regenerate the figures for Why Are AI-Assisted ML Papers So Hard to Follow?"""

import argparse
import json
from pathlib import Path
from shutil import copyfile

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
DEFAULT_OUTPUT = ROOT / "figures"
DPI = 220
PLOT_STYLE = {
    "font.family": "DejaVu Sans",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#cbd5e1",
    "axes.labelcolor": "#0f172a",
    "xtick.color": "#334155",
    "ytick.color": "#334155",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
}

C_RAMP = "#0072B2"
C_CLUT = "#7E3AF2"
C_FLOW = "#D55E00"
C_TEAL = "#009E73"
C_SLATE = "#475569"
C_AMBER = "#D97706"
C_HUM = "#64748b"

DIMS = [
    ("no_ramp_up", "No Ramp-Up", C_RAMP),
    ("fluff_and_clutter", "Narrative Clutter", C_CLUT),
    ("broken_flow", "Broken Flow", C_FLOW),
]
COHORTS_4 = [
    ("iclr_human_pre2023", "Pre-2023 Human ICLR\n(n = 500)", "Human ICLR", False),
    ("fars_paired_human", "Topic-Matched Human ML\n(n = 143)", "Human ML", False),
    ("agents4science_cs", "Agents4Science (AI)\n(n = 178)", "Agents4Science", True),
    ("fars_ai", "FARS ML (AI)\n(n = 143)", "FARS ML", True),
]


def save_fig(fig, output: Path, stem: str) -> Path:
    png = output / f"{stem}.png"
    fig.savefig(png, dpi=DPI, bbox_inches="tight")
    fig.savefig(output / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)
    return png


def mean_and_bootstrap_ci(values):
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    lower, upper = bootstrap_ci(finite)
    return float(finite.mean()), lower, upper


def bootstrap_ci(vals, n_boot=5000, seed=42):
    arr = np.asarray(vals, float)
    rng = np.random.default_rng(seed)
    boots = rng.choice(arr, size=(n_boot, len(arr)), replace=True).mean(axis=1)
    return float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def round_half_up(val: float, decimals: int = 1) -> float:
    scale = 10 ** decimals
    return float(np.floor(val * scale + 0.5) / scale) if val >= 0 else float(-np.floor(-val * scale + 0.5) / scale)


def build_fig1_cohort_indices(cdf: pd.DataFrame, output: Path) -> Path:
    """Clean 1x3 horizontal dot-and-95%-CI comparison across the 4 provenance-confirmed cohorts."""
    fig, axes = plt.subplots(1, 3, figsize=(11.6, 3.55), sharey=True, gridspec_kw={"wspace": 0.18})
    ys = [3.0, 2.0, 0.85, -0.15]  # small extra gap between Human and AI groups

    for idx, (dimension, dim_title, ai_color) in enumerate(DIMS):
        col = f"uws_clm_{dimension}"
        ax = axes[idx]
        ax.axvline(0.0, color="#94a3b8", linestyle="--", linewidth=1.05, zorder=1)
        ax.axhline(1.425, color="#e2e8f0", linestyle="-", linewidth=1.1, zorder=1)

        # Subtle shaded band behind AI cohorts for clear visual separation
        ax.axhspan(-0.70, 1.425, color="#f8fafc", zorder=0)

        for y, (ck, _long_lbl, _short_lbl, is_ai) in zip(ys, COHORTS_4):
            m, lo, hi = mean_and_bootstrap_ci(cdf[cdf["cohort"] == ck][col].values)
            c = ai_color if is_ai else C_HUM
            ax.plot([0.0, m], [y, y], color=c, linewidth=2.2 if is_ai else 1.6, alpha=0.45 if is_ai else 0.35, zorder=2)
            ax.errorbar([m], [y], xerr=[[m - lo], [hi - m]], fmt="none",
                        ecolor=c, elinewidth=1.8, capsize=3.4, zorder=3)
            ax.scatter([m], [y], s=95 if is_ai else 80,
                       color=c if is_ai else "white",
                       edgecolors=c if not is_ai else "white",
                       linewidths=2.0 if not is_ai else 1.2,
                       zorder=4)
            # Clean direct value label placed clear of CI whisker
            if m >= 0:
                ax.text(hi + 0.06, y, f"{m:+.2f}", va="center", ha="left",
                        fontsize=8.9, fontweight="bold" if is_ai else "normal", color=c)
            else:
                ax.text(lo - 0.06, y, f"{m:+.2f}", va="center", ha="right",
                        fontsize=8.9, fontweight="bold" if is_ai else "normal", color=c)

        ax.set_title(dim_title, loc="left", fontsize=11.4, fontweight="bold", color=ai_color, pad=10)
        ax.set_xlim(-1.18, 1.38)
        ax.set_ylim(-0.68, 3.55)
        ax.set_xticks([-1.0, -0.5, 0.0, 0.5, 1.0])
        ax.tick_params(axis="x", labelsize=9.0)
        ax.grid(axis="x", linestyle=":", alpha=0.45, zorder=0)
        if idx == 0:
            ax.set_yticks(ys)
            ax.set_yticklabels([c[1] for c in COHORTS_4], fontsize=9.2, color="#0f172a")
            ax.text(1.33, 3.38, "Human", ha="right", va="top", fontsize=8.3, color="#64748b", style="italic")
            ax.text(1.33, 1.30, "AI-generated", ha="right", va="top", fontsize=8.3, color="#475569", style="italic")
        else:
            ax.tick_params(axis="y", length=0)
            ax.spines["left"].set_visible(False)

    fig.text(0.57, 0.01, "Index score (weighted standardized features; mean ± 95% bootstrap CI)",
             ha="center", va="bottom", fontsize=9.4, color="#334155")
    fig.subplots_adjust(left=0.20, right=0.985, top=0.87, bottom=0.17)
    return save_fig(fig, output, "fig1_cohort_indices")


def build_fig2_controlled_method_rewrites(df: pd.DataFrame, output: Path) -> Path:
    h = df[df["condition"] == "human_orig"].set_index("passage_id")
    models = ["llm_g25_flash", "llm_g31_pro", "llm_gpt5_mini"]

    specs = [
        ("LLM-rated fluency (1–5)", "holistic_fluency", 1.0, C_TEAL, (2.6, 4.8), "{:.2f}", 2),
        ("Distinct non-generic words in first 80 words", "m_open_burst80", 80.0, C_RAMP, (8.0, 42.5), "{:.1f}", 1),
        ("Mean distinct words per 50-word window", "m_mattr50", 50.0, C_FLOW, (32.0, 45.0), "{:.1f}", 1),
    ]

    fig, axes = plt.subplots(3, 1, figsize=(9.4, 4.85), gridspec_kw={"hspace": 0.78})
    rng = np.random.default_rng(11)

    for idx, (title, col, scale, ai_color, xlim, fmt, dec) in enumerate(specs):
        ax = axes[idx]
        hv = h[col].values * scale
        lv = np.zeros(len(h))
        for mc in models:
            sub = df[df["condition"] == mc].set_index("passage_id").reindex(h.index)
            lv += (sub[col].values * scale) / len(models)

        hm = float(np.mean(hv))
        hlo, hhi = bootstrap_ci(hv)
        lm = float(np.mean(lv))
        llo, lhi = bootstrap_ci(lv)

        yj_h = rng.uniform(0.18, 0.36, size=len(hv))
        yj_l = rng.uniform(-0.36, -0.18, size=len(lv))
        ax.scatter(hv, yj_h, s=22, color="#64748b", alpha=0.35, edgecolors="none", zorder=2)
        ax.scatter(lv, yj_l, s=22, color=ai_color, alpha=0.35, edgecolors="none", zorder=2)

        ax.errorbar([hm], [0.0], xerr=[[hm - hlo], [hhi - hm]], fmt="none", ecolor="#64748b", elinewidth=1.6, capsize=3.2, zorder=3)
        ax.errorbar([lm], [0.0], xerr=[[lm - llo], [lhi - lm]], fmt="none", ecolor=ai_color, elinewidth=1.6, capsize=3.2, zorder=3)

        arr = FancyArrowPatch((hm, 0.0), (lm, 0.0), arrowstyle="-|>", mutation_scale=13,
                              linewidth=2.4, color=ai_color, shrinkA=7, shrinkB=8, zorder=4)
        ax.add_patch(arr)
        ax.scatter([hm], [0.0], s=110, color="#64748b", edgecolors="white", linewidths=1.3, zorder=5)
        ax.scatter([lm], [0.0], s=120, color=ai_color, edgecolors="white", linewidths=1.3, zorder=6)

        # Direct labels on Row 1 only (replaces verbose legend!)
        if idx == 0:
            ax.text(hm, -0.22, "Human", ha="center", va="top", fontsize=9.2, fontweight="bold", color="#475569")
            ax.text(lm, 0.22, "LLM", ha="center", va="bottom", fontsize=9.2, fontweight="bold", color=ai_color)

        # Single clean right-hand value pair (consistent half-up rounding)
        hm_s = fmt.format(round_half_up(hm, dec))
        lm_s = fmt.format(round_half_up(lm, dec))
        ax.text(1.03, 0.0, f"{hm_s}  →  ", transform=ax.get_yaxis_transform(), va="center", ha="left",
                fontsize=10.2, color="#64748b")
        ax.text(1.145, 0.0, lm_s, transform=ax.get_yaxis_transform(), va="center", ha="left",
                fontsize=10.6, fontweight="bold", color=ai_color)

        # Single-line row title
        ax.text(0.0, 1.12, title, transform=ax.transAxes, ha="left", va="bottom",
                fontsize=11.0, fontweight="bold", color="#0f172a")

        ax.set_yticks([])
        ax.set_ylim(-0.56, 0.56)
        ax.set_xlim(xlim[0], xlim[1])
        ax.spines["left"].set_visible(False)
        ax.spines["bottom"].set_color("#cbd5e1")
        ax.tick_params(axis="x", labelsize=9.5)
        ax.grid(axis="x", linestyle=":", alpha=0.45, zorder=0)

    fig.subplots_adjust(left=0.04, right=0.80, top=0.92, bottom=0.08)
    return save_fig(fig, output, "fig2_controlled_method_rewrites")


def build_fig3_iclr_trajectories(df_ho: pd.DataFrame, output: Path) -> Path:
    years = list(range(2018, 2028))

    fig, axes = plt.subplots(1, 3, figsize=(11.8, 3.55), sharey=True, gridspec_kw={"wspace": 0.18})

    for idx, (uws_k, label, color) in enumerate(DIMS):
        ax = axes[idx]
        col = f"uws_clm_{uws_k}"
        base = float(df_ho[df_ho["year"] <= 2022][col].dropna().mean())
        ys = [float(df_ho[df_ho["year"] == y][col].dropna().mean()) - base for y in years]

        ax.axhline(0.0, color="#94a3b8", linestyle="-", linewidth=1.0, zorder=1)
        ax.axvline(2023.5, color="#94a3b8", linestyle="--", linewidth=1.15, zorder=1)
        ax.axvline(2025.5, color="#94a3b8", linestyle="--", linewidth=1.15, zorder=1)

        ax.plot(years, ys, color=color, marker="o", linewidth=2.6, markersize=6.2,
                markeredgecolor="white", markeredgewidth=1.1, zorder=4)

        ax.set_title(label, loc="left", fontsize=11.6, fontweight="bold", color=color, pad=10)

        if idx == 0:
            ax.text(2023.35, 1.15, "ChatGPT", ha="right", va="top",
                    fontsize=8.4, color="#64748b", style="italic")
            ax.text(2025.35, 1.15, "Coding\nagents", ha="right", va="top",
                    fontsize=8.4, color="#64748b", style="italic")
            ax.text(2020.2, -0.08, "'18–'22 avg", ha="center", va="top",
                    fontsize=8.6, color="#64748b")
            ax.set_ylabel("Change in index from 2018–2022 mean", fontsize=9.6)

        ax.set_xticks(years)
        ax.set_xticklabels([f"'{str(y)[2:]}" for y in years], fontsize=8.8)
        ax.set_xlim(2017.55, 2027.45)
        ax.set_ylim(-0.20, 1.22)
        ax.tick_params(axis="y", labelsize=9.2)
        ax.grid(axis="y", linestyle=":", alpha=0.45, zorder=0)

    fig.subplots_adjust(left=0.07, right=0.985, top=0.86, bottom=0.14)
    return save_fig(fig, output, "fig3_iclr_10yr_trajectories")


def build_fig4_prompting_intervention(df: pd.DataFrame, output: Path) -> Path:
    df = df.copy()
    df["adj_overlap_pct"] = (1.0 - df["m_inv_overlap"]) * 100.0
    df["uniq_per_50"] = df["m_mattr50"] * 50.0
    src = df.groupby(["prompt_cond", "passage_id"])[["uniq_per_50", "adj_overlap_pct", "m_open_terms80"]].mean().reset_index()

    llm_conds = [
        ("standard", "Standard", "#64748b"),
        ("generic", "Generic", "#64748b"),
        ("targeted", "Targeted", None),
    ]
    specs = [
        ("Mean distinct words per 50-word window", "uniq_per_50", C_FLOW, (32.5, 45.0), "{:.1f}"),
        ("Adjacent sentence word overlap (%)", "adj_overlap_pct", C_TEAL, (0.0, 12.2), "{:.1f}%"),
        ("Distinct non-generic words in first 80 words", "m_open_terms80", C_RAMP, (10.0, 42.5), "{:.1f}"),
    ]

    fig, axes = plt.subplots(3, 1, figsize=(9.4, 5.85), gridspec_kw={"hspace": 0.62})
    rng = np.random.default_rng(19)

    for idx, (title, col, dim_color, xlim, fmt) in enumerate(specs):
        ax = axes[idx]
        hum_vals = src[src["prompt_cond"] == "human_orig"][col].values
        hum_mu = float(np.mean(hum_vals))
        hum_lo, hum_hi = bootstrap_ci(hum_vals)

        ax.axvspan(hum_lo, hum_hi, color="#e2e8f0", alpha=0.55, zorder=0)
        ax.axvline(hum_mu, color="#475569", linestyle="--", linewidth=1.4, zorder=1)
        if idx == 0:
            ax.text(hum_mu, 2.52, "Human", ha="center", va="bottom",
                    fontsize=9.2, fontweight="bold", color="#475569")

        ys = [2.0, 1.0, 0.0]
        for y, (ck, _clab, base_col) in zip(ys, llm_conds):
            vals = src[src["prompt_cond"] == ck][col].values
            mu = float(np.mean(vals))
            lo, hi = bootstrap_ci(vals)
            is_tgt = (ck == "targeted")
            col_use = dim_color if is_tgt else base_col

            ax.plot([hum_mu, mu], [y, y], color=col_use, linewidth=2.5 if is_tgt else 1.5,
                    alpha=0.88 if is_tgt else 0.36, zorder=2)

            yj = rng.uniform(-0.14, 0.14, size=len(vals))
            ax.scatter(vals, np.full(len(vals), y) + yj, s=16, color=col_use, alpha=0.26, edgecolors="none", zorder=3)
            ax.errorbar([mu], [y], xerr=[[mu - lo], [hi - mu]], fmt="none", ecolor=col_use, elinewidth=1.8, capsize=3.2, zorder=4)
            ax.scatter([mu], [y], s=115 if is_tgt else 75, color=col_use, edgecolors="white", linewidths=1.3, zorder=5)

            ax.text(1.025, y, fmt.format(round_half_up(mu, 1)), transform=ax.get_yaxis_transform(), va="center", ha="left",
                    fontsize=10.4, fontweight="bold" if is_tgt else "normal",
                    color=dim_color if is_tgt else "#64748b")

        ax.text(0.0, 1.09, title, transform=ax.transAxes, ha="left", va="bottom",
                fontsize=11.0, fontweight="bold", color="#0f172a")

        ax.set_yticks(ys)
        ax.set_yticklabels([c[1] for c in llm_conds], fontsize=10.2, color="#1e293b")
        ax.set_ylim(-0.60, 2.65)
        ax.set_xlim(xlim[0], xlim[1])
        ax.spines["left"].set_color("#cbd5e1")
        ax.spines["bottom"].set_color("#cbd5e1")
        ax.tick_params(axis="x", labelsize=9.4)
        ax.grid(axis="x", linestyle=":", alpha=0.45, zorder=0)

    fig.subplots_adjust(left=0.14, right=0.89, top=0.93, bottom=0.06)
    return save_fig(fig, output, "fig4_prompting_intervention")


def build_fig_s1_constituent_metrics(cdf: pd.DataFrame, output: Path) -> Path:
    """3x3 small-multiples breakdown of all 9 constituent metrics in interpretable units across the 4 provenance cohorts."""
    grid_specs = [
        # Row 0: No Ramp-Up
        [
            ("p1_intuition_def", "Fraction of sentences without\nframing cues", 1.0, "{:.2f}", (0.91, 1.005), C_RAMP),
            ("p1_lex_dens_intro", "Intro lexical density\n(content-word share)", 1.0, "{:.2f}", (0.60, 0.76), C_RAMP),
            ("p1_open_jargon_meth80", "Method opening terms\n(non-generic words / 80w)", 80.0, "{:.1f}", (21.5, 42.5), C_RAMP),
        ],
        # Row 1: Narrative Clutter
        [
            ("p2_full_seed_p", "Seed & stat-test mentions\n(per 1,000 main-body words)", 10.0, "{:.2f}", (-0.05, 1.10), C_CLUT),
            ("p2_narr_inline_paren", "Inline stat parentheticals\n(per 1,000 passage words)", 10.0, "{:.2f}", (-0.04, 0.78), C_CLUT),
            ("p2_narr_num_dump", "Numerical expressions\n(per 1,000 passage words)", 10.0, "{:.1f}", (-0.3, 12.2), C_CLUT),
        ],
        # Row 2: Broken Flow
        [
            ("p3_meth_inv_overlap", "Method inv. adj. overlap\n(1 − Jaccard)", 1.0, "{:.3f}", (0.918, 0.968), C_FLOW),
            ("p3_exp_inv_overlap", "Expts inv. adj. overlap\n(1 − Jaccard)", 1.0, "{:.3f}", (0.928, 0.968), C_FLOW),
            ("p3_narr_mattr50", "Narrative local diversity\n(unique words / 50w)", 50.0, "{:.1f}", (39.3, 44.8), C_FLOW),
        ],
    ]
    row_titles = [
        ("No Ramp-Up", C_RAMP),
        ("Narrative Clutter", C_CLUT),
        ("Broken Flow", C_FLOW),
    ]

    fig, axes = plt.subplots(3, 3, figsize=(11.8, 7.8), sharey=True, gridspec_kw={"wspace": 0.16, "hspace": 0.56})
    ys = [3.0, 2.0, 0.85, -0.15]

    for r in range(3):
        for c_i in range(3):
            ax = axes[r, c_i]
            col, title, scale, fmt, xlim, ai_color = grid_specs[r][c_i]
            ax.axhline(1.425, color="#e2e8f0", linestyle="-", linewidth=1.0, zorder=1)
            ax.axhspan(-0.70, 1.425, color="#f8fafc", zorder=0)

            span = xlim[1] - xlim[0]
            for y, (ck, _long_lbl, _short_lbl, is_ai) in zip(ys, COHORTS_4):
                m, lo, hi = mean_and_bootstrap_ci(cdf[cdf["cohort"] == ck][col].values * scale)
                clr = ai_color if is_ai else C_HUM
                ax.errorbar([m], [y], xerr=[[m - lo], [hi - m]], fmt="none",
                            ecolor=clr, elinewidth=1.6, capsize=2.8, zorder=3)
                ax.scatter([m], [y], s=62 if is_ai else 54,
                           color=clr if is_ai else "white",
                           edgecolors=clr if not is_ai else "white",
                           linewidths=1.8 if not is_ai else 1.0,
                           zorder=4)
                dec = int(fmt.split(".")[1][0])
                m_lbl = fmt.format(round_half_up(m, dec))
                # Place value label to right unless near right edge
                if hi + 0.16 * span < xlim[1]:
                    ax.text(hi + 0.025 * span, y, m_lbl, va="center", ha="left",
                            fontsize=8.0, fontweight="bold" if is_ai else "normal", color=clr)
                else:
                    ax.text(lo - 0.025 * span, y, m_lbl, va="center", ha="right",
                            fontsize=8.0, fontweight="bold" if is_ai else "normal", color=clr)

            ax.set_title(title, loc="left", fontsize=9.3, fontweight="bold", color="#0f172a", pad=6)
            ax.set_xlim(xlim[0], xlim[1])
            ax.set_ylim(-0.68, 3.55)
            ax.tick_params(axis="x", labelsize=8.2)
            ax.grid(axis="x", linestyle=":", alpha=0.45, zorder=0)
            if c_i == 0:
                ax.set_yticks(ys)
                ax.set_yticklabels([x[2] for x in COHORTS_4], fontsize=8.6, color="#0f172a")
                r_lbl, r_col = row_titles[r]
                ax.text(-0.44, 0.50, r_lbl, transform=ax.transAxes, rotation=90,
                        va="center", ha="center", fontsize=10.2, fontweight="bold", color=r_col)
            else:
                ax.tick_params(axis="y", length=0)
                ax.spines["left"].set_visible(False)

    fig.suptitle("Constituent-Metric Breakdown Across Human and AI-Generated Paper Collections (Mean ± 95% CI)",
                 x=0.55, y=0.985, fontsize=11.4, fontweight="bold", color="#0f172a")
    fig.subplots_adjust(left=0.16, right=0.985, top=0.91, bottom=0.05)
    return save_fig(fig, output, "fig_s1_constituent_metrics")


def build_fig_s1_provenance_cohorts(cdf: pd.DataFrame, output: Path) -> Path:
    cohorts = [
        ("iclr_human_pre2023", "Pre-2023 Human ICLR\n(n = 500)"),
        ("fars_paired_human", "Topic-Matched Human ML\n(n = 143)"),
        ("iclr2027_desk_rejected", "ICLR 2027 Desk-Rejected*\n(n = 500)"),
        ("agents4science_cs", "Agents4Science CS (AI)\n(n = 178)"),
        ("fars_ai", "FARS ML (AI)\n(n = 143)"),
    ]
    fig, ax = plt.subplots(figsize=(10.2, 4.3))
    x = np.arange(len(cohorts))
    w = 0.25
    for idx_i, (uws_k, label, color) in enumerate(DIMS):
        col = f"uws_clm_{uws_k}"
        means, err_lo, err_hi = [], [], []
        for c in cohorts:
            vals = cdf[cdf["cohort"] == c[0]][col].dropna().values
            m = float(np.mean(vals))
            lo, hi = bootstrap_ci(vals)
            means.append(m)
            err_lo.append(m - lo)
            err_hi.append(hi - m)
        ax.bar(x + (idx_i - 1) * w, means, yerr=[err_lo, err_hi], width=w, capsize=2.8, color=color, alpha=0.90, label=label)

    ax.axhline(0, color=C_SLATE, linewidth=1.0)
    ax.axvline(1.5, color="#cbd5e1", linestyle="--", linewidth=1.0)
    ax.axvline(2.5, color="#cbd5e1", linestyle="--", linewidth=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels([c[1] for c in cohorts], fontsize=8.4)
    ax.set_ylabel("Index score (weighted standardized features; ± 95% CI)", fontsize=8.8)
    ax.set_title("Human Baselines, AI-Generated Collections, and Observational Desk-Rejected ICLR 2027 Papers", fontsize=10.4, fontweight="bold")
    ax.legend(frameon=False, loc="upper left", ncol=3, fontsize=8.8)
    ax.grid(axis="y", linestyle=":", alpha=0.45)
    fig.text(
        0.01,
        -0.04,
        "*ICLR 2027 Desk-Rejected papers do not have verified AI provenance; included only as an observational reference.",
        fontsize=8.0,
        color="#64748b",
    )
    fig.tight_layout()
    return save_fig(fig, output, "fig_s1_provenance_cohorts")


def build_fig2_narrative_clutter_cohorts(cdf: pd.DataFrame, output: Path) -> Path:
    cohorts = [
        ("iclr_human_pre2023", "Human ICLR ('18–'22)", "#94a3b8", False),
        ("fars_paired_human", "Human ML (FARS topics)", "#94a3b8", False),
        ("agents4science_cs", "Agents4Science (AI)", C_CLUT, True),
        ("fars_ai", "FARS (AI)", C_CLUT, True),
    ]

    fig, ax = plt.subplots(figsize=(9.0, 3.15))
    ys = np.arange(len(cohorts))[::-1]

    for y, (ck, label, color, is_ai) in zip(ys, cohorts):
        vals = cdf[cdf["cohort"] == ck]["p2_narr_num_dump"].dropna().values * 10.0
        m = float(np.mean(vals))
        lo, hi = bootstrap_ci(vals)
        ax.barh([y], [m], height=0.52, color=color, alpha=0.88 if is_ai else 0.78, edgecolor="none", zorder=2)
        ax.errorbar([m], [y], xerr=[[m - lo], [hi - m]], fmt="none", ecolor="#1e293b", elinewidth=1.6, capsize=3.2, zorder=4)
        ax.text(hi + 0.28, y, f"{m:.1f}", va="center", ha="left",
                fontsize=11.0, fontweight="bold",
                color=C_CLUT if is_ai else "#475569")

    ax.axhline(1.5, color="#e2e8f0", linestyle="--", linewidth=1.1, zorder=1)
    ax.set_yticks(ys)
    ax.set_yticklabels([c[1] for c in cohorts], fontsize=10.6, color="#0f172a")
    ax.set_xlim(0, 11.6)
    ax.tick_params(axis="x", labelsize=9.6)
    ax.grid(axis="x", linestyle=":", alpha=0.45, zorder=0)

    ax.set_title("Numerical expressions per 1,000 words (Abstract, Intro, Method passages)",
                 loc="left", fontsize=11.8, fontweight="bold", color="#0f172a", pad=12)
    fig.subplots_adjust(left=0.26, right=0.97, top=0.84, bottom=0.14)
    return save_fig(fig, output, "fig2_narrative_clutter_cohorts")


def build_fig_s2_temporal_robustness(df_ho: pd.DataFrame, sens: dict, output: Path) -> Path:
    years = list(range(2018, 2028))

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.3), sharey=True)
    for i, (uws_k, label, color) in enumerate(DIMS):
        ax = axes[i]
        col = f"uws_clm_{uws_k}"
        s = sens[uws_k]
        y_uws = [s["yearly_final_uws"][str(y)] for y in years]
        y_eq = [s["yearly_final_eq"][str(y)] for y in years]
        y_beq = [s["yearly_blind_eq"][str(y)] for y in years]
        y_buws = [s["yearly_blind_uws"][str(y)] for y in years]
        p25 = [float(df_ho[df_ho["year"] == y][col].dropna().quantile(0.25)) for y in years]
        p75 = [float(df_ho[df_ho["year"] == y][col].dropna().quantile(0.75)) for y in years]

        ax.fill_between(years, p25, p75, color=color, alpha=0.11, label="Between-paper IQR (25th–75th)" if i == 0 else None)
        ax.plot(years, y_uws, color=color, marker="o", linewidth=2.3, markersize=4.5, label="Final UWS (primary)" if i == 0 else None)
        ax.plot(years, y_eq, color="#0f172a", linestyle="--", linewidth=1.4, label="Final Equal-Weight" if i == 0 else None)
        ax.plot(years, y_beq, color=C_TEAL, linestyle="-.", linewidth=1.5, label="Temporal-Blind Equal-Weight" if i == 0 else None)
        ax.plot(years, y_buws, color=C_AMBER, linestyle=":", linewidth=1.7, label="Temporal-Blind UWS" if i == 0 else None)

        ax.axvline(2023.5, color="#94a3b8", linestyle="--", linewidth=1.0)
        ax.axhline(0, color="#cbd5e1", linestyle=":", linewidth=0.9)
        ax.set_title(label, fontsize=10.8, fontweight="bold", color=color)
        ax.set_xticks(years)
        ax.set_xticklabels([f"'{str(y)[2:]}" for y in years], fontsize=8.2)
        ax.set_xlabel("ICLR Year", fontsize=8.6)
        ax.grid(axis="y", linestyle=":", alpha=0.4)
        ax.text(
            0.03,
            0.96,
            f"d27 Final UWS: {s['d27_final_uws']:+.2f}\nd27 Blind EQ:  {s['d27_blind_eq']:+.2f}\nd27 Blind UWS: {s['d27_blind_uws']:+.2f}",
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=7.8,
            bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor="#e2e8f0", alpha=0.95),
        )

    axes[0].set_ylabel("Index score (weighted standardized features)", fontsize=8.8)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.03), ncol=5, fontsize=8.0, frameon=False)
    fig.suptitle(
        "Robustness Check: Final UWS vs. Equal-Weight, Temporal-Blind Selection, and Between-Paper Spread (IQR)",
        y=1.10,
        fontsize=11.4,
        fontweight="bold",
        color="#0f172a",
    )
    fig.tight_layout()
    return save_fig(fig, output, "fig_s2_temporal_robustness")


def render_figures(output: Path = DEFAULT_OUTPUT, *, data: Path = DATA) -> dict[str, Path]:
    """Regenerate all data figures and copy the conceptual illustration."""
    output = Path(output)
    data = Path(data)
    output.mkdir(parents=True, exist_ok=True)
    cohorts = pd.read_parquet(data / "cohort_scores.parquet")
    historical = pd.read_parquet(data / "historical_scores.parquet")
    rewrites = pd.read_csv(data / "rewrite_scores.csv")
    prompts = pd.read_csv(data / "prompting_scores.csv")
    sensitivity = json.loads((data / "historical_sensitivity.json").read_text())
    diagram = ROOT / "assets" / "fig0_writer_reader_asymmetry.png"
    with plt.rc_context(PLOT_STYLE):
        return {
            "Figure 0": Path(copyfile(diagram, output / diagram.name)),
            "Figure 1": build_fig1_cohort_indices(cohorts, output),
            "Figure 2": build_fig2_controlled_method_rewrites(rewrites, output),
            "Figure 3": build_fig3_iclr_trajectories(historical, output),
            "Figure 4": build_fig4_prompting_intervention(prompts, output),
            "Figure S1": build_fig_s1_constituent_metrics(cohorts, output),
            "Figure S2": build_fig_s1_provenance_cohorts(cohorts, output),
            "Figure S3": build_fig2_narrative_clutter_cohorts(cohorts, output),
            "Figure S4": build_fig_s2_temporal_robustness(historical, sensitivity, output),
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA, help="Directory with exported figure inputs")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    for figure, path in render_figures(args.output, data=args.data).items():
        print(f"{figure}: {path}")
