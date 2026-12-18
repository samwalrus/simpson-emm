"""Unified v2 engine for simpson-emm: Exceptional Model Mining as a Diagnostic for
Simpson's Paradox and Good-Mittal Amalgamation Paradoxes.

Key statistical components:
  1. Exact Robinson (1950) K-way within/between decomposition:
       beta_D = (1 - w_B) * beta_within(P) + w_B * beta_between(P)
  2. Exact paired influence-function sandwich SE for (beta_within(P) - beta_D),
     yielding heteroscedasticity-robust Wald z-statistics (Q_Shift) and 95% CIs
     for the exact amalgamation slope distortion.
  3. Simultaneous Rademacher multiplier bootstrap (Chernozhukov, Chetverikov & Kato, 2013)
     calibrating the EXACT reported max_P Q_Shift(P) across all M candidate partitions —
     controlling false alarms under linear nulls, pure intercept shifts, pure exposure shifts,
     crossed (exposure + intercept) nulls, ordinary effect modification, and heteroscedasticity.
  4. Separate multiplicity-adjusted Sign Reversal Confirmation (Q_Rev + p_rev_confirm),
     requiring pooled slope significance (|z_D|), calibrated distortion (p_amalg), AND
     multiplicity-adjusted opposite-signed HC3 stratum slopes.
  5. Published regression EMM baselines: Leman et al. (2008) slope-difference test,
     Duivesteijn et al. (2012) Cook's distance measure, and calibrated K-way column/pair scan.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
import pandas as pd
from scipy.stats import norm

from .candidates import (
    DiagnosticConfig,
    PartitionPool,
    PartitionRule,
    build_column_stratified_pool,
    build_partition_pool,
)


@dataclass
class PartitionDiagnosticRecord:
    """Complete diagnostic summary for a single canonical K-way or cross-classified partition."""

    rule: PartitionRule
    n_valid_strata: int
    covered_frac: float
    beta_global: float
    se_global_hc3: float
    beta_within: float
    beta_between: float
    slope_shift: float          # beta_within - beta_global
    se_shift: float             # exact paired sandwich SE(beta_within - beta_global)
    ci95_shift: Tuple[float, float]
    rel_slope_shift: float      # |beta_within - beta_global| / |beta_global|
    w_between: float            # Robinson between-stratum share of X variance
    stratum_slopes: Tuple[float, ...]
    stratum_ses_hc3: Tuple[float, ...]
    stratum_counts: Tuple[int, ...]
    min_stratum_slope: float
    max_stratum_slope: float
    is_amalgamation: bool       # beta_global strictly outside [min_k beta_k, max_k beta_k]
    is_reversal: bool           # all supported strata strictly opposite in sign to beta_global
    frac_strata_shifted: float  # share of supported strata shifted in same direction as beta_within - beta_global
    q_shift: float              # exact paired Wald z = |beta_within - beta_global| / se_shift
    q_rev: float                # min opposite-signed HC3 z across supported strata if is_reversal else 0.0
    z_within_opp: float         # opposite-signed robust Wald z of pooled within-stratum slope
    p_rev_confirm: float        # multiplicity-adjusted reversal confirmation p-value


@dataclass
class CalibrationSummary:
    """Global multiplier-bootstrap calibration result for the exact reported max statistic."""

    observed_max_shift: float
    p_amalg: float
    p_amalg_is_floor: bool
    null_mean: float
    null_q95: float
    n_bootstrap: int
    n_partitions_valid: int
    beta_global: float
    se_global_hc3: float
    z_global: float
    p_global: float
    observed_max_rev: float
    z_rev_threshold: float
    p_rev_confirm: float


def _ols_hc3(x: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    """Simple OLS slope and exact HC3 heteroscedasticity-consistent standard error."""
    n = len(x)
    if n < 4:
        return 0.0, np.inf
    xc = x - x.mean()
    sxx = float(xc @ xc)
    if sxx <= 1e-12:
        return 0.0, np.inf
    yc = y - y.mean()
    beta = float((xc @ yc) / sxx)
    e = yc - beta * xc
    h = (1.0 / n) + (xc * xc) / sxx
    denom = np.maximum(1.0 - h, 1e-6)
    meat = float(np.sum((xc * (e / denom)) ** 2))
    se = float(np.sqrt(max(meat / (sxx * sxx), 1e-18)))
    return beta, se


def evaluate_partition_pool(
    x: np.ndarray,
    y: np.ndarray,
    pool: PartitionPool,
    n_bootstrap: Optional[int] = None,
    alpha: Optional[float] = None,
    seed: Optional[int] = None,
) -> Tuple[List[PartitionDiagnosticRecord], CalibrationSummary]:
    """Score every partition in ``pool`` and calibrate the exact maximum via Rademacher multiplier bootstrap."""
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    n = len(x)
    cfg = pool.config
    n_boot = cfg.n_bootstrap if n_bootstrap is None else int(n_bootstrap)
    alp = cfg.alpha if alpha is None else float(alpha)
    sd = cfg.seed if seed is None else int(seed)

    xm, ym = float(x.mean()), float(y.mean())
    xc, yc = x - xm, y - ym
    ssx_D = max(float(xc @ xc), 1e-12)
    beta_D, se_D_hc3 = _ols_hc3(x, y)
    z_D = beta_D / se_D_hc3 if np.isfinite(se_D_hc3) and se_D_hc3 > 0 else 0.0
    p_D = float(2.0 * norm.sf(abs(z_D)))
    e_D = yc - beta_D * xc
    df_scale_D = float(np.sqrt(n / max(n - 2, 1)))
    psi_D = df_scale_D * (xc * e_D) / ssx_D
    s_opp = -1.0 if beta_D > 0.0 else 1.0

    M = len(pool)
    if M == 0:
        cal = CalibrationSummary(
            0.0, 1.0, False, 0.0, 0.0, n_boot, 0, beta_D, se_D_hc3, z_D, p_D, 0.0, np.inf, 1.0
        )
        return [], cal

    valid_records: List[PartitionDiagnosticRecord] = []
    phi_rows: List[np.ndarray] = []

    for m in range(M):
        rule = pool.rules[m]
        codes = pool.strata_codes[m]
        K = int(codes.max()) + 1
        cnts = np.bincount(codes, minlength=K)
        nonempty = cnts > 0
        k_nonempty = int(np.sum(nonempty))
        if k_nonempty < 2:
            continue

        safe_cnts = np.maximum(cnts, 1)
        x_bar = np.bincount(codes, weights=x, minlength=K) / safe_cnts
        y_bar = np.bincount(codes, weights=y, minlength=K) / safe_cnts

        xw = x - x_bar[codes]
        yw = y - y_bar[codes]
        ssx_k = np.bincount(codes, weights=xw * xw, minlength=K)
        sxy_k = np.bincount(codes, weights=xw * yw, minlength=K)

        # Supported strata for slope range check & reversal test
        supp_mask = (cnts >= cfg.min_stratum_n) & ((ssx_k / safe_cnts) > 1e-8)
        supp_ids = np.flatnonzero(supp_mask)
        if len(supp_ids) < 2:
            continue
        cov_frac = float(np.sum(cnts[supp_ids])) / n
        if cov_frac < cfg.min_covered_frac:
            continue

        # Exact Robinson (1950) within/between decomposition across all nonempty cells
        ssx_w = float(np.sum(ssx_k))
        if ssx_w <= 1e-12:
            continue
        beta_within = float(np.sum(sxy_k) / ssx_w)
        b_xx = float(np.sum(cnts * ((x_bar - xm) ** 2)))
        b_xy = float(np.sum(cnts * (x_bar - xm) * (y_bar - ym)))
        w_between = b_xx / ssx_D
        beta_between = b_xy / b_xx if b_xx > 1e-12 else 0.0

        # Per-stratum slopes directly from bincount sums; compute HC3 SEs only when all strata oppose beta_D
        beta_k_all = sxy_k[supp_ids] / ssx_k[supp_ids]
        b_list = beta_k_all.tolist()
        c_list = cnts[supp_ids].astype(int).tolist()

        min_bk = float(np.min(beta_k_all))
        max_bk = float(np.max(beta_k_all))
        is_amalg = (beta_D < min_bk) or (beta_D > max_bk)
        is_rev = (abs(beta_D) > 1e-12) and bool(np.all((s_opp * beta_k_all) > 0.0))

        se_list: List[float] = []
        if is_rev:
            for k_id in supp_ids:
                mk = codes == k_id
                _, sek = _ols_hc3(x[mk], y[mk])
                se_list.append(sek)

        # Exact paired influence-function sandwich SE for (beta_within - beta_D)
        ew = yw - beta_within * xw
        # Zero out any singleton cell (cnt == 1) explicitly
        if np.any(cnts == 1):
            ew = np.where(cnts[codes] > 1, ew, 0.0)
        df_scale_W = float(np.sqrt(n / max(n - k_nonempty - 1, 1)))
        psi_W = df_scale_W * (xw * ew) / ssx_w
        phi = psi_W - psi_D
        se_shift = float(np.sqrt(max(float(phi @ phi), 1e-18)))

        delta = beta_within - beta_D
        ci_lo = delta - 1.959963984540054 * se_shift
        ci_hi = delta + 1.959963984540054 * se_shift
        rel_shift = abs(delta) / max(abs(beta_D), 1e-12)

        # Exact paired Wald distortion z-statistic (matches calibrated multiplier bootstrap statistic identically)
        q_shift = 0.0 if abs(delta) <= 1e-12 else (abs(delta) / se_shift)
        dir_sign = 1.0 if delta > 0.0 else -1.0
        frac_shifted = float(sum(1 for bk in b_list if dir_sign * (bk - beta_D) > 0.0)) / len(b_list) if abs(delta) > 1e-12 else 0.0
        q_rev = min((s_opp * bk) / sek for bk, sek in zip(b_list, se_list)) if is_rev else 0.0
        q_rev = max(0.0, float(q_rev))
        se_within = float(np.sqrt(max(float(psi_W @ psi_W), 1e-18)))
        z_within_opp = max(0.0, float((s_opp * beta_within) / se_within)) if is_rev else 0.0

        phi_rows.append(phi / se_shift)
        valid_records.append(
            PartitionDiagnosticRecord(
                rule=rule,
                n_valid_strata=len(supp_ids),
                covered_frac=cov_frac,
                beta_global=beta_D,
                se_global_hc3=se_D_hc3,
                beta_within=beta_within,
                beta_between=beta_between,
                slope_shift=delta,
                se_shift=se_shift,
                ci95_shift=(ci_lo, ci_hi),
                rel_slope_shift=rel_shift,
                w_between=w_between,
                stratum_slopes=tuple(b_list),
                stratum_ses_hc3=tuple(se_list),
                stratum_counts=tuple(c_list),
                min_stratum_slope=min_bk,
                max_stratum_slope=max_bk,
                is_amalgamation=is_amalg,
                is_reversal=is_rev,
                frac_strata_shifted=frac_shifted,
                q_shift=float(q_shift),
                q_rev=float(q_rev),
                z_within_opp=float(z_within_opp),
                p_rev_confirm=1.0,  # filled after global calibration
            )
        )

    M_valid = len(valid_records)
    if M_valid == 0:
        cal = CalibrationSummary(
            0.0, 1.0, False, 0.0, 0.0, n_boot, 0, beta_D, se_D_hc3, z_D, p_D, 0.0, np.inf, 1.0
        )
        return [], cal

    obs_max_shift = max(r.q_shift for r in valid_records)
    obs_max_rev = max(r.q_rev for r in valid_records)

    # Simultaneous Rademacher multiplier bootstrap: ONE matmul (M_valid, n) @ (n, B)
    phi_mat = np.vstack(phi_rows)
    rng = np.random.default_rng(sd)
    W = rng.choice(np.array([-1.0, 1.0]), size=(n, n_boot))
    boot_t = np.abs(phi_mat @ W)
    boot_max = boot_t.max(axis=0)
    n_ge = int(np.sum(boot_max >= obs_max_shift - 1e-12)) if obs_max_shift > 0.0 else n_boot
    p_amalg = float((1 + n_ge) / (n_boot + 1)) if obs_max_shift > 0.0 else 1.0
    p_floor = (n_ge == 0) and (obs_max_shift > 0.0)

    # Multiplicity-adjusted Reversal Confirmation (IUT across distortion, pooled sign,
    # Bonferroni pooled within-stratum reversal, and per-stratum opposite-sign agreement)
    z_rev_thr = float(norm.ppf(1.0 - alp / max(M_valid, 1)))
    for r in valid_records:
        if r.is_reversal and r.q_rev > 0.0 and r.z_within_opp > 0.0:
            p_within_bonf = min(1.0, M_valid * float(norm.sf(r.z_within_opp)))
            p_worst_stratum = float(norm.sf(r.q_rev))
            r.p_rev_confirm = max(p_amalg, p_D, p_within_bonf, p_worst_stratum)
        else:
            r.p_rev_confirm = 1.0

    global_p_rev = min(r.p_rev_confirm for r in valid_records)

    cal = CalibrationSummary(
        observed_max_shift=float(obs_max_shift),
        p_amalg=p_amalg,
        p_amalg_is_floor=p_floor,
        null_mean=float(np.mean(boot_max)),
        null_q95=float(np.quantile(boot_max, 0.95)),
        n_bootstrap=n_boot,
        n_partitions_valid=M_valid,
        beta_global=beta_D,
        se_global_hc3=se_D_hc3,
        z_global=z_D,
        p_global=p_D,
        observed_max_rev=float(obs_max_rev),
        z_rev_threshold=z_rev_thr,
        p_rev_confirm=float(global_p_rev),
    )
    return valid_records, cal


def rank_records(
    records: List[PartitionDiagnosticRecord],
    rank_by: str = "q_shift",
) -> List[PartitionDiagnosticRecord]:
    """Deterministically rank scored partitions (preferring simpler rules on exact ties)."""
    if rank_by == "q_shift":
        return sorted(
            records,
            key=lambda r: (-round(r.q_shift, 10), -round(r.q_rev, 10), r.rule.depth, r.rule.rule_id),
        )
    if rank_by == "q_rev":
        return sorted(
            records,
            key=lambda r: (-round(r.q_rev, 10), -round(r.q_shift, 10), r.rule.depth, r.rule.rule_id),
        )
    raise ValueError(f"Unknown rank_by='{rank_by}'")


def diagnose_simpson_emm(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    feature_cols: Optional[Sequence[str]] = None,
    config: Optional[DiagnosticConfig] = None,
    *,
    max_depth: Optional[int] = None,
    min_support: Optional[float] = None,
    n_bootstrap: Optional[int] = None,
    max_candidates: Optional[int] = None,
    top_k: int = 5,
    seed: Optional[int] = None,
) -> Dict:
    """High-level one-call diagnostic for Simpson's and Good-Mittal amalgamation paradoxes."""
    base_cfg = config or DiagnosticConfig()
    cfg = DiagnosticConfig(
        max_depth=base_cfg.max_depth if max_depth is None else max_depth,
        min_support=base_cfg.min_support if min_support is None else min_support,
        min_stratum_n=base_cfg.min_stratum_n,
        min_covered_frac=base_cfg.min_covered_frac,
        categorical_max_unique=base_cfg.categorical_max_unique,
        max_k_strata=base_cfg.max_k_strata,
        quantiles=base_cfg.quantiles,
        max_candidates=base_cfg.max_candidates if max_candidates is None else max_candidates,
        include_kway_categorical=base_cfg.include_kway_categorical,
        include_binary_splits=base_cfg.include_binary_splits,
        n_bootstrap=base_cfg.n_bootstrap if n_bootstrap is None else n_bootstrap,
        alpha=base_cfg.alpha,
        seed=base_cfg.seed if seed is None else seed,
    )

    cols = list(feature_cols) if feature_cols is not None else [c for c in df.columns if c not in (x_col, y_col)]
    used_cols = [x_col, y_col] + cols
    n_input = int(len(df))
    na_by_col = {c: int(df[c].isna().sum()) for c in used_cols if int(df[c].isna().sum()) > 0}
    sub = df[used_cols].dropna().reset_index(drop=True)
    n_used = int(len(sub))
    n_dropped = n_input - n_used

    x = sub[x_col].to_numpy(dtype=np.float64)
    y = sub[y_col].to_numpy(dtype=np.float64)

    warnings_list: List[str] = []
    if n_dropped > 0:
        warnings_list.append(f"Dropped {n_dropped} of {n_input} rows with missing values ({na_by_col}).")
    uniq_y = np.unique(y[~np.isnan(y)])
    if len(uniq_y) == 2 and set(uniq_y.tolist()).issubset({0.0, 1.0}):
        warnings_list.append(
            "Binary 0/1 outcome detected: linear OLS slopes on a binary outcome can produce "
            "functional-form nonlinearity alerts when X correlates with a covariate even without confounding."
        )

    pool = build_partition_pool(sub, cols, config=cfg)
    records, cal = evaluate_partition_pool(x, y, pool)
    top_shift = rank_records(records, "q_shift")
    top_rev = rank_records(records, "q_rev")

    if cal.p_amalg <= cfg.alpha and cal.p_rev_confirm <= cfg.alpha and cal.observed_max_rev > 0.0:
        status = "SIMPSON_REVERSAL_ALERT"
    elif cal.p_amalg <= cfg.alpha and cal.observed_max_shift > 0.0:
        status = "AMALGAMATION_ALERT"
    else:
        status = "NO_ALERT"

    return {
        "status": status,
        "n_input": n_input,
        "n": n_used,
        "n_dropped": n_dropped,
        "dropped_by_col": na_by_col,
        "warnings": warnings_list,
        "config": cfg.to_dict(),
        "x_col": x_col,
        "y_col": y_col,
        "feature_cols": cols,
        "beta_global": cal.beta_global,
        "se_global_hc3": cal.se_global_hc3,
        "p_global": cal.p_global,
        "n_partitions_tested": cal.n_partitions_valid,
        "pool_capped": pool.capped,
        "calibration": cal,
        "top_q_shift": top_shift[:top_k],
        "top_q_rev": top_rev[:top_k],
    }


# ==================== PUBLISHED EMM & STRATIFIED BASELINES ====================

def evaluate_leman_emm(
    x: np.ndarray,
    y: np.ndarray,
    pool: PartitionPool,
    n_bootstrap: int = 199,
    seed: int = 42,
) -> Dict:
    """Published baseline 1: Leman, Feelders & Knobbe (2008) regression EMM.

    Scores binary splits (S, not S) by the subgroup-vs-complement slope-difference z-statistic
      |beta_S - beta_{not S}| / sqrt(SE(beta_S)^2 + SE(beta_{not S})^2),
    calibrated over the pool via simultaneous Rademacher multiplier bootstrap on (psi_S - psi_{not S}).
    """
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    n = len(x)
    beta_D, _ = _ols_hc3(x, y)
    s_opp = -1.0 if beta_D > 0.0 else 1.0

    rows = []
    phi_rows = []
    for m, rule in enumerate(pool.rules):
        if rule.kind != "binary":
            continue
        mask = pool.primary_masks[m] > 0
        n_s = int(mask.sum())
        n_c = n - n_s
        if n_s < pool.config.min_stratum_n or n_c < pool.config.min_stratum_n:
            continue
        xs, ys = x[mask], y[mask]
        xc_s = xs - xs.mean()
        sxx_s = float(xc_s @ xc_s)
        xc_c = x[~mask] - x[~mask].mean()
        sxx_c = float(xc_c @ xc_c)
        if sxx_s / n_s <= 1e-8 or sxx_c / n_c <= 1e-8:
            continue
        b_s, se_s = _ols_hc3(xs, ys)
        b_c, se_c = _ols_hc3(x[~mask], y[~mask])
        se_diff = float(np.sqrt(se_s * se_s + se_c * se_c))
        z_diff = abs(b_s - b_c) / max(se_diff, 1e-18)

        # Influence vector for (beta_S - beta_C)
        psi = np.zeros(n, dtype=np.float64)
        es = (ys - ys.mean()) - b_s * xc_s
        ec = (y[~mask] - y[~mask].mean()) - b_c * xc_c
        psi[mask] = np.sqrt(n_s / max(n_s - 2, 1)) * (xc_s * es) / sxx_s
        psi[~mask] = -np.sqrt(n_c / max(n_c - 2, 1)) * (xc_c * ec) / sxx_c
        se_inf = float(np.sqrt(max(float(psi @ psi), 1e-18)))
        phi_rows.append(psi / se_inf)

        is_rev = (abs(beta_D) > 1e-12) and (s_opp * b_s > 0.0) and (s_opp * b_c > 0.0)
        is_amalg = (beta_D < min(b_s, b_c)) or (beta_D > max(b_s, b_c))
        rows.append({
            "rule": rule.rule_id,
            "score": float(z_diff),
            "beta_sub": float(b_s),
            "beta_comp": float(b_c),
            "is_reversal": bool(is_rev),
            "is_amalgamation": bool(is_amalg),
        })

    if not rows:
        return {"max_score": 0.0, "p_value": 1.0, "top5_has_rev": False, "top5_has_amalg": False, "top_rules": []}

    rows.sort(key=lambda r: (-r["score"], r["rule"]))
    obs_max = rows[0]["score"]
    phi_mat = np.vstack(phi_rows)
    rng = np.random.default_rng(seed)
    W = rng.choice(np.array([-1.0, 1.0]), size=(n, n_bootstrap))
    boot_max = np.abs(phi_mat @ W).max(axis=0)
    p_val = float((1 + int(np.sum(boot_max >= obs_max - 1e-12))) / (n_bootstrap + 1))

    top5 = rows[:5]
    return {
        "max_score": float(obs_max),
        "p_value": p_val,
        "top5_has_rev": any(r["is_reversal"] for r in top5),
        "top5_has_amalg": any(r["is_amalgamation"] for r in top5),
        "top_rules": top5,
    }


def _cooks_max_binary(masks: np.ndarray, x: np.ndarray, y: np.ndarray, min_n: int = 10) -> np.ndarray:
    """Exact subset Cook's distance (Duivesteijn, Feelders & Knobbe, 2012) for binary subgroups."""
    n = len(x)
    xm, ym = float(x.mean()), float(y.mean())
    xc, yc = x - xm, y - ym
    ssx = max(float(xc @ xc), 1e-12)
    bD = float((xc @ yc) / ssx)
    aD = ym - bD * xm
    eD = y - (aD + bD * x)
    sigma2_D = max(float(eD @ eD) / max(n - 2, 1), 1e-12)

    ns = masks.sum(axis=1)
    sx = masks @ x
    sy = masks @ y
    sxx = masks @ (x * x)
    sxy = masks @ (x * y)
    safe_ns = np.maximum(ns, 1.0)
    mxs = sx / safe_ns
    mys = sy / safe_ns
    vxx = np.maximum(sxx - ns * mxs * mxs, 0.0)
    vxy = sxy - ns * mxs * mys
    valid = (ns >= min_n) & ((n - ns) >= min_n) & ((vxx / safe_ns) > 1e-8)
    bS = np.where(valid, vxy / np.maximum(vxx, 1e-12), bD)
    aS = mys - bS * mxs

    # Cook's distance quadratic form: ((theta_S - theta_D)^T (X_S^T X_S) (theta_S - theta_D)) / (2 * sigma2_D)
    da = aS - aD
    db = bS - bD
    quad = ns * (da * da) + 2.0 * sx * (da * db) + sxx * (db * db)
    return np.where(valid, quad / (2.0 * sigma2_D), 0.0)


def evaluate_cooks_emm(
    x: np.ndarray,
    y: np.ndarray,
    pool: PartitionPool,
    n_permutations: int = 99,
    seed: int = 42,
) -> Dict:
    """Published baseline 2: Duivesteijn, Feelders & Knobbe (2012) Cook's distance regression EMM."""
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    n = len(x)
    bin_idx = [i for i, r in enumerate(pool.rules) if r.kind == "binary"]
    if not bin_idx:
        return {"max_score": 0.0, "p_value": 1.0, "top_rule": None}

    masks = pool.primary_masks[bin_idx].astype(np.float64)
    obs_scores = _cooks_max_binary(masks, x, y, min_n=pool.config.min_stratum_n)
    best_i = int(np.argmax(obs_scores))
    obs_max = float(obs_scores[best_i])

    # Calibrate against linear null via residual permutation (Duivesteijn & Knobbe, 2011)
    xm, ym = float(x.mean()), float(y.mean())
    xc, yc = x - xm, y - ym
    bD = float((xc @ yc) / max(float(xc @ xc), 1e-12))
    yhat = ym + bD * xc
    resid = y - yhat
    rng = np.random.default_rng(seed)
    ge = 0
    for _ in range(n_permutations):
        yb = yhat + resid[rng.permutation(n)]
        if float(_cooks_max_binary(masks, x, yb, min_n=pool.config.min_stratum_n).max()) >= obs_max - 1e-12:
            ge += 1
    p_val = float((1 + ge) / (n_permutations + 1))
    return {
        "max_score": obs_max,
        "p_value": p_val,
        "top_rule": pool.rules[bin_idx[best_i]].rule_id,
    }


def evaluate_stratified_column_scan(
    df: pd.DataFrame,
    x: np.ndarray,
    y: np.ndarray,
    feature_cols: Sequence[str],
    max_depth: int = 2,
    config: Optional[DiagnosticConfig] = None,
) -> Tuple[List[PartitionDiagnosticRecord], CalibrationSummary]:
    """Strong competitor baseline: calibrated K-way stratified scan over single columns and column pairs."""
    cfg = config or DiagnosticConfig(max_depth=max_depth)
    pool = build_column_stratified_pool(df, feature_cols, max_depth=max_depth, config=cfg)
    recs, cal = evaluate_partition_pool(x, y, pool)
    return rank_records(recs, "q_shift"), cal
