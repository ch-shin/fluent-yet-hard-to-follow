"""Multi-signal Weak Supervision index aggregator powered by official
`SprocketLab/universalizing-weak-supervision` (`uws`, Shin et al., ICLR 2022).

Supports both official UWS label models:
  - `method="metric_triplet"` (default) / `"metric_lstsq"`: calls
    `uws.label_model.triplets.individual_distances` on pairwise squared Euclidean distances
    (supports `groups=` for correlated LF families) with inverse-variance precision weights.
  - `method="gaussian_clm_triplet"` / `"gaussian_clm_lstsq"`: calls
    `uws.label_model.regression.ContinuousLabelModel(solver="structured", standardize=True)`
    to recover LF accuracies `thetas` and Gaussian posterior mean weights.

All signals are oriented so HIGHER = GREATER reading friction.
"""
from dataclasses import dataclass, field
from itertools import combinations
from typing import Optional, Sequence

import numpy as np
import pandas as pd
from uws.label_model.regression import ContinuousLabelModel
from uws.label_model.triplets import individual_distances


@dataclass
class IndexFit:
    name: str
    signals: list[str]
    means: dict[str, float]
    stds: dict[str, float]
    sigma2: dict[str, float]
    weights: dict[str, float]
    fallback_equal: bool
    pairwise_corr: dict[str, float]
    method: str = "metric_triplet"
    thetas: dict[str, float] = field(default_factory=dict)


def fit_uws_index(
    df: pd.DataFrame,
    signals: list[str],
    *,
    name: str = "index",
    method: str = "metric_triplet",
    groups: Optional[Sequence] = None,
    sigma2_floor: float = 0.20,
    sigma2_ceil: float = 3.00,
    min_pair_n: int = 10,
) -> IndexFit:
    """Fit official UWS (`SprocketLab/universalizing-weak-supervision`) weights on `df`."""
    means, stds, z_cols, active, active_groups = {}, {}, {}, [], []
    for idx, col in enumerate(signals):
        if col not in df.columns:
            continue
        vals = pd.to_numeric(df[col], errors="coerce")
        mu = float(vals.mean())
        sd = float(vals.std(ddof=1))
        if np.isfinite(mu) and np.isfinite(sd) and sd > 1e-9:
            means[col] = mu
            stds[col] = sd
            z_cols[col] = (vals - mu) / sd
            active.append(col)
            if groups is not None:
                active_groups.append(groups[idx])

    m = len(active)
    if m < 3:
        w = {c: round(1.0 / max(m, 1), 4) for c in active}
        return IndexFit(
            name=name, signals=active, means=means, stds=stds,
            sigma2={c: 1.0 for c in active}, weights=w, fallback_equal=True,
            pairwise_corr={}, method=method,
        )

    zdf = pd.DataFrame(z_cols)
    E = np.zeros((m, m), dtype=float)
    pcorr = {}
    for i, j in combinations(range(m), 2):
        a, b = active[i], active[j]
        sub = zdf[[a, b]].dropna()
        if len(sub) >= min_pair_n:
            d2 = float(np.mean((sub[a].values - sub[b].values) ** 2))
            r = float(np.corrcoef(sub[a].values, sub[b].values)[0, 1])
        else:
            d2, r = 2.0, 0.0
        E[i, j] = E[j, i] = d2
        pcorr[f"{a}__vs__{b}"] = round(r, 3)

    if method in ("gaussian_clm_triplet", "gaussian_clm_lstsq"):
        est = "median_triplet" if method == "gaussian_clm_triplet" else "lstsq"
        sub_cc = zdf[active].dropna()
        if len(sub_cc) >= min_pair_n:
            try:
                clm = ContinuousLabelModel(estimator=est, solver="structured", standardize=True)
                clm.fit(sub_cc.values, var_Y=1.0, mean_Y=0.0)
                w_raw = np.asarray(clm.weights_, dtype=float)
                th = np.asarray(clm.thetas, dtype=float)
                # Guard against sign flip or Heywood collapse if requested
                if np.all(np.isfinite(w_raw)) and np.sum(np.abs(w_raw)) > 1e-8:
                    w_norm = w_raw / np.sum(np.abs(w_raw))
                    return IndexFit(
                        name=name, signals=active, means=means, stds=stds,
                        sigma2={c: round(float(v), 4) for c, v in zip(active, clm.noise_var_)},
                        weights={c: round(float(v), 4) for c, v in zip(active, w_norm)},
                        fallback_equal=False, pairwise_corr=pcorr, method=method,
                        thetas={c: round(float(v), 4) for c, v in zip(active, th)},
                    )
            except Exception:
                pass
        # Fallback to equal weights if CLM fails / degenerate
        w = {c: round(1.0 / m, 4) for c in active}
        return IndexFit(
            name=name, signals=active, means=means, stds=stds,
            sigma2={c: 1.0 for c in active}, weights=w, fallback_equal=True,
            pairwise_corr=pcorr, method=method,
        )

    # Official UWS metric-space triplet / lstsq estimator (`uws.label_model.triplets.individual_distances`)
    tri_method = "lstsq" if method == "metric_lstsq" else "median_triplet"
    use_groups = active_groups if (groups is not None and len(set(active_groups)) >= 3) else None
    raw_e = individual_distances(E, method=tri_method, groups=use_groups, clip=False)
    sigma2 = {c: round(float(np.clip(val, sigma2_floor, sigma2_ceil)), 4) for c, val in zip(active, raw_e)}

    off_diag = [E[i, j] for i, j in combinations(range(m), 2)]
    if all(v >= 1.98 for v in off_diag):
        w = {c: round(1.0 / m, 4) for c in active}
        return IndexFit(
            name=name, signals=active, means=means, stds=stds,
            sigma2=sigma2, weights=w, fallback_equal=True, pairwise_corr=pcorr, method=method,
        )

    inv_var = {c: 1.0 / sigma2[c] for c in active}
    tot = sum(inv_var.values())
    weights = {c: round(inv_var[c] / tot, 4) for c in active}
    return IndexFit(
        name=name, signals=active, means=means, stds=stds,
        sigma2=sigma2, weights=weights, fallback_equal=False, pairwise_corr=pcorr, method=method,
    )


def apply_uws_index(df: pd.DataFrame, fit: IndexFit) -> tuple[pd.Series, pd.Series]:
    """Apply a fitted IndexFit to `df`, returning (uws_score, equal_weight_score) handling NaNs per row."""
    if not fit.signals:
        nan_s = pd.Series(np.nan, index=df.index)
        return nan_s, nan_s

    zmat = np.column_stack([
        (pd.to_numeric(df[c], errors="coerce").values - fit.means[c]) / fit.stds[c]
        if c in df.columns else np.full(len(df), np.nan)
        for c in fit.signals
    ])
    wvec = np.array([fit.weights[c] for c in fit.signals], dtype=float)
    mask = np.isfinite(zmat)
    z_clean = np.where(mask, zmat, 0.0)

    w_obs = mask * wvec[None, :]
    w_denom = np.abs(w_obs).sum(axis=1)
    uws = np.where(w_denom > 0, (z_clean * w_obs).sum(axis=1) / np.where(w_denom > 0, w_denom, 1.0), np.nan)

    n_obs = mask.sum(axis=1)
    eq = np.where(n_obs > 0, z_clean.sum(axis=1) / np.where(n_obs > 0, n_obs, 1.0), np.nan)
    return pd.Series(np.round(uws, 4), index=df.index), pd.Series(np.round(eq, 4), index=df.index)
