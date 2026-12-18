"""Compact 1D REML random-intercept model & 5-fold cross-fitted double residualization.

Used strictly for the optional post-adjustment follow-up audit (e.g., checking for nested
sexual-dimorphism amalgamation distortion after adjusting for species on Palmer Penguins).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple
import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.model_selection import StratifiedKFold


@dataclass
class CrossFitREMLResult:
    """Cross-fitted double-residualized exposure and outcome after random-intercept adjustment."""

    x_tilde: np.ndarray
    y_tilde: np.ndarray
    beta_adjusted: float
    se_adjusted: float


def _fit_1d_reml_intercept(y: np.ndarray, groups: np.ndarray) -> Tuple[float, Dict]:
    """Exact closed-form profile REML for y_ij = mu + u_i + e_ij."""
    y = np.asarray(y, dtype=np.float64)
    uniq, inv, cnts = np.unique(groups, return_inverse=True, return_counts=True)
    n = len(y)
    sums = np.bincount(inv, weights=y)
    means = sums / cnts
    ss_within = float(np.sum((y - means[inv]) ** 2))

    def neg_reml(log_ratio: float) -> float:
        lam = float(np.exp(log_ratio))  # tau^2 / sigma^2
        w = cnts / (1.0 + lam * cnts)
        w_sum = float(np.sum(w))
        mu_hat = float(np.sum(w * means) / max(w_sum, 1e-12))
        quad = ss_within + float(np.sum(w * (means - mu_hat) ** 2))
        sigma2 = max(quad / max(n - 1, 1), 1e-12)
        logdet_v = float(np.sum(np.log1p(lam * cnts)))
        return 0.5 * ((n - 1) * np.log(sigma2) + logdet_v + np.log(max(w_sum, 1e-12)))

    res = minimize_scalar(neg_reml, bounds=(-12.0, 12.0), method="bounded")
    lam = float(np.exp(res.x))
    w = cnts / (1.0 + lam * cnts)
    mu_hat = float(np.sum(w * means) / max(float(np.sum(w)), 1e-12))
    blup = (lam * cnts / (1.0 + lam * cnts)) * (means - mu_hat)
    return mu_hat, {g: float(b) for g, b in zip(uniq, blup)}


def cross_fit_double_residualize(
    x: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    n_splits: int = 5,
    random_state: int = 42,
) -> CrossFitREMLResult:
    """5-fold stratified cross-fitted REML double residualization of both X and Y on groups."""
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    groups = np.asarray(groups)
    n = len(x)
    x_hat = np.empty(n, dtype=np.float64)
    y_hat = np.empty(n, dtype=np.float64)

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    for tr, te in skf.split(np.zeros(n), groups):
        mux, bx = _fit_1d_reml_intercept(x[tr], groups[tr])
        muy, by = _fit_1d_reml_intercept(y[tr], groups[tr])
        x_hat[te] = mux + np.array([bx.get(g, 0.0) for g in groups[te]], dtype=np.float64)
        y_hat[te] = muy + np.array([by.get(g, 0.0) for g in groups[te]], dtype=np.float64)

    xt = x - x_hat
    yt = y - y_hat
    ssx = max(float(xt @ xt), 1e-12)
    beta = float((xt @ yt) / ssx)
    e = yt - beta * xt
    se = float(np.sqrt(max(float(np.sum((xt * e) ** 2)) / (ssx * ssx), 1e-18)))
    return CrossFitREMLResult(x_tilde=xt, y_tilde=yt, beta_adjusted=beta, se_adjusted=se)
