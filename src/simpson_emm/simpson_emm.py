"""Exceptional Model Mining as a Diagnostic for Simpson's Paradox.

Implements:
  1. Exact algebraic pooled-slope decomposition (Proposition 1):
       beta_D = w_S * beta_S + w_{not S} * beta_{not S} + w_B * beta_between
  2. Fast 6-matvec vectorized Simpson-Diagnostic EMM quality measures:
       - Q_Rev(S):   Two-sided sign-reversal quality (min opposite-signed z-score across S and not S)
       - Q_Shift(S): Two-sided aggregation-shift quality (detects both sign reversals and severe attenuation)
     Both measures are strictly invariant to linear rescaling of X and Y, strictly symmetric
     between S and not S (allowing clean deduplication to distinct partitions), and algebraically
     zero under pure effect modification when E[X | S] = E[X | not S].
  3. Conventional EMM signature analyzer (RQ1): quantifies global-local sign flips,
     two-sided complement reversals, and cross-attribute proxy convergence in top-k rules.
  4. Single-column Simpson scan baseline (for head-to-head comparison against depth-2 EMM).
  5. Vectorized global search permutation calibration under the no-paradox linear null.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
import pandas as pd

from .candidates import CandidatePool, CandidateRule, build_candidate_pool


@dataclass
class SimpsonPartitionRecord:
    """Diagnostic record for a single candidate partition (S, not S)."""

    rule: CandidateRule
    support: float
    beta_global: float
    beta_sub: float
    beta_comp: float
    se_sub: float
    se_comp: float
    beta_within: float
    beta_between: float
    w_sub: float
    w_comp: float
    w_between: float
    is_two_sided_reversal: bool
    is_two_sided_shift: bool
    q_rev: float
    q_shift: float
    q_conv_sqrt: float


@dataclass
class SimpsonCalibrationResult:
    """Global permutation test result for max_r Q(r) across a candidate pool."""

    metric: str
    observed_max: float
    p_value: float
    null_mean: float
    null_q95: float
    n_permutations: int
    n_partitions_tested: int
    p_resid: float = 1.0
    p_exp: float = 1.0
    mode: str = "intersection_union"


def deduplicate_complement_partitions(pool: CandidatePool) -> Tuple[List[CandidateRule], np.ndarray]:
    """Deduplicate exact complement pairs (S and 1 - S) so each binary partition is scored once.

    Keeps the minority side (support <= 0.5) as the canonical representative for readability.
    """
    if len(pool) == 0:
        return [], pool.masks
    n = pool.masks.shape[1]
    seen = set()
    kept_rules: List[CandidateRule] = []
    kept_masks: List[np.ndarray] = []
    # Sort so smaller-support side is encountered first
    sups = pool.masks.mean(axis=1)
    order = np.argsort(sups)
    for idx in order:
        m = pool.masks[idx]
        m_bool = m > 0.5
        k1 = m_bool.tobytes()
        k2 = (~m_bool).tobytes()
        if k1 in seen or k2 in seen:
            continue
        seen.add(k1)
        kept_rules.append(pool.rules[idx])
        kept_masks.append(m)
    return kept_rules, np.vstack(kept_masks) if kept_masks else np.zeros((0, n), dtype=np.float64)


def _ols_hc3_se(x: np.ndarray, y: np.ndarray) -> float:
    """Exact HC3 heteroscedasticity-consistent standard error for simple OLS slope."""
    n = len(x)
    if n < 4:
        return np.inf
    xc = x - x.mean()
    sxx = float(xc @ xc)
    if sxx <= 1e-12:
        return np.inf
    yc = y - y.mean()
    b = float((xc @ yc) / sxx)
    e = yc - b * xc
    # Leverage for simple regression: h_i = 1/n + xc_i^2 / sxx
    h = (1.0 / n) + (xc * xc) / sxx
    denom = np.maximum(1.0 - h, 1e-6)
    meat = float(np.sum((xc * (e / denom)) ** 2))
    var_b = meat / (sxx * sxx)
    return float(np.sqrt(max(var_b, 1e-18)))


def compute_simpson_scores_vectorized(
    masks: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    min_part_n: int = 10,
    min_x_var: float = 1e-8,
    use_hc3: bool = False,
) -> Dict[str, np.ndarray]:
    """Compute Q_Rev, Q_Shift, and exact Proposition-1 decomposition via 6 matvecs."""
    M, n = masks.shape
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    nf = float(n)

    # Global totals
    tot_x = float(x.sum())
    tot_x2 = float(np.dot(x, x))
    tot_y = float(y.sum())
    tot_y2 = float(np.dot(y, y))
    tot_xy = float(np.dot(x, y))

    ss_xx_tot = max(tot_x2 - (tot_x * tot_x) / nf, 1e-12)
    ss_xy_tot = tot_xy - (tot_x * tot_y) / nf
    beta_d = ss_xy_tot / ss_xx_tot

    if M == 0:
        empty = np.zeros(0, dtype=np.float64)
        return {
            "beta_d": np.array(beta_d),
            "beta_sub": empty, "beta_comp": empty,
            "se_sub": empty, "se_comp": empty,
            "beta_within": empty, "beta_between": empty,
            "w_sub": empty, "w_comp": empty, "w_between": empty,
            "support": empty, "valid": np.zeros(0, dtype=bool),
            "q_rev": empty, "q_shift": empty, "q_conv_sqrt": empty,
            "is_rev": np.zeros(0, dtype=bool), "is_shift": np.zeros(0, dtype=bool),
        }

    # 6 matrix-vector products for S
    n_s = masks.sum(axis=1)
    sx_s = masks @ x
    sxx_s_raw = masks @ (x * x)
    sy_s = masks @ y
    syy_s_raw = masks @ (y * y)
    sxy_s_raw = masks @ (x * y)

    # Exact complement totals by subtraction (0 extra matvecs)
    n_c = nf - n_s
    sx_c = tot_x - sx_s
    sxx_c_raw = tot_x2 - sxx_s_raw
    sy_c = tot_y - sy_s
    syy_c_raw = tot_y2 - syy_s_raw
    sxy_c_raw = tot_xy - sxy_s_raw

    safe_ns = np.maximum(n_s, 1.0)
    safe_nc = np.maximum(n_c, 1.0)

    mx_s = sx_s / safe_ns
    my_s = sy_s / safe_ns
    mx_c = sx_c / safe_nc
    my_c = sy_c / safe_nc

    ss_xx_s = np.maximum(sxx_s_raw - (sx_s * sx_s) / safe_ns, 0.0)
    ss_yy_s = np.maximum(syy_s_raw - (sy_s * sy_s) / safe_ns, 0.0)
    ss_xy_s = sxy_s_raw - (sx_s * sy_s) / safe_ns

    ss_xx_c = np.maximum(sxx_c_raw - (sx_c * sx_c) / safe_nc, 0.0)
    ss_yy_c = np.maximum(syy_c_raw - (sy_c * sy_c) / safe_nc, 0.0)
    ss_xy_c = sxy_c_raw - (sx_c * sy_c) / safe_nc

    valid = (
        (n_s >= min_part_n)
        & (n_c >= min_part_n)
        & (ss_xx_s / safe_ns > min_x_var)
        & (ss_xx_c / safe_nc > min_x_var)
    )

    beta_s = np.where(valid, ss_xy_s / np.maximum(ss_xx_s, 1e-12), 0.0)
    beta_c = np.where(valid, ss_xy_c / np.maximum(ss_xx_c, 1e-12), 0.0)

    # Exact OLS standard errors
    sse_s = np.maximum(ss_yy_s - beta_s * ss_xy_s, 0.0)
    sse_c = np.maximum(ss_yy_c - beta_c * ss_xy_c, 0.0)
    se_s = np.where(valid, np.sqrt(np.maximum((sse_s / np.maximum(n_s - 2.0, 1.0)) / np.maximum(ss_xx_s, 1e-12), 1e-18)), np.inf)
    se_c = np.where(valid, np.sqrt(np.maximum((sse_c / np.maximum(n_c - 2.0, 1.0)) / np.maximum(ss_xx_c, 1e-12), 1e-18)), np.inf)

    # Proposition 1 exact algebraic decomposition
    sup = n_s / nf
    b_xx = nf * sup * (1.0 - sup) * ((mx_s - mx_c) ** 2)
    b_xy = nf * sup * (1.0 - sup) * (mx_s - mx_c) * (my_s - my_c)
    w_s = ss_xx_s / ss_xx_tot
    w_c = ss_xx_c / ss_xx_tot
    w_b = b_xx / ss_xx_tot
    beta_within = np.where(
        (ss_xx_s + ss_xx_c) > 1e-12,
        (ss_xy_s + ss_xy_c) / np.maximum(ss_xx_s + ss_xx_c, 1e-12),
        beta_d,
    )
    beta_between = np.where(
        np.abs(mx_s - mx_c) > 1e-12,
        (my_s - my_c) / np.where(np.abs(mx_s - mx_c) > 1e-12, mx_s - mx_c, 1.0),
        0.0,
    )

    # Conventional EMM Q^sqrt on standardized scale for direct comparison
    sd_x = max(float(np.std(x)), 1e-12)
    sd_y = max(float(np.std(y)), 1e-12)
    q_conv_sqrt = np.where(
        valid,
        np.sqrt(np.maximum(sup, 1e-12)) * (ss_xx_s / safe_ns / (sd_x ** 2)) * np.abs(beta_s - beta_d) * (sd_x / sd_y),
        0.0,
    )

    # Opposite sign relative to pooled slope
    if abs(beta_d) <= 1e-12:
        is_rev = np.zeros(M, dtype=bool)
        q_rev = np.zeros(M, dtype=np.float64)
    else:
        s_opp = -1.0 if beta_d > 0.0 else 1.0
        is_rev = valid & ((s_opp * beta_s) > 0.0) & ((s_opp * beta_c) > 0.0)
        if use_hc3 and np.any(is_rev):
            se_s = se_s.copy()
            se_c = se_c.copy()
            for idx in np.flatnonzero(is_rev):
                m_bool = masks[idx] > 0.5
                se_s[idx] = _ols_hc3_se(x[m_bool], y[m_bool])
                se_c[idx] = _ols_hc3_se(x[~m_bool], y[~m_bool])
        z_s_rev = np.where(is_rev, (s_opp * beta_s) / se_s, 0.0)
        z_c_rev = np.where(is_rev, (s_opp * beta_c) / se_c, 0.0)
        q_rev = np.where(is_rev, np.maximum(np.minimum(z_s_rev, z_c_rev), 0.0), 0.0)

    # Two-sided aggregation shift (both sides strictly above OR both strictly below beta_D)
    d_s = beta_s - beta_d
    d_c = beta_c - beta_d
    both_above = valid & (d_s > 0.0) & (d_c > 0.0)
    both_below = valid & (d_s < 0.0) & (d_c < 0.0)
    is_shift = both_above | both_below

    if use_hc3 and np.any(is_shift & (~is_rev)):
        se_s = se_s.copy()
        se_c = se_c.copy()
        for idx in np.flatnonzero(is_shift & (~is_rev)):
            m_bool = masks[idx] > 0.5
            se_s[idx] = _ols_hc3_se(x[m_bool], y[m_bool])
            se_c[idx] = _ols_hc3_se(x[~m_bool], y[~m_bool])

    z_up = np.where(both_above, np.minimum(d_s / se_s, d_c / se_c), 0.0)
    z_dn = np.where(both_below, np.minimum((-d_s) / se_s, (-d_c) / se_c), 0.0)
    q_shift = np.maximum(np.maximum(z_up, z_dn), 0.0)

    return {
        "beta_d": np.array(beta_d),
        "beta_sub": beta_s,
        "beta_comp": beta_c,
        "se_sub": se_s,
        "se_comp": se_c,
        "beta_within": beta_within,
        "beta_between": beta_between,
        "w_sub": w_s,
        "w_comp": w_c,
        "w_between": w_b,
        "support": sup,
        "valid": valid,
        "q_rev": q_rev,
        "q_shift": q_shift,
        "q_conv_sqrt": q_conv_sqrt,
        "is_rev": is_rev,
        "is_shift": is_shift,
    }


def score_simpson_emm(
    x: np.ndarray,
    y: np.ndarray,
    pool: CandidatePool,
    rank_by: str = "q_rev",
    deduplicate: bool = True,
    min_part_n: int = 10,
    use_hc3: bool = True,
) -> List[SimpsonPartitionRecord]:
    """Score and rank candidate partitions as Simpson's Paradox diagnostics."""
    if deduplicate:
        rules, masks = deduplicate_complement_partitions(pool)
    else:
        rules, masks = pool.rules, pool.masks

    res = compute_simpson_scores_vectorized(
        masks, x, y, min_part_n=min_part_n, use_hc3=use_hc3
    )
    beta_d = float(res["beta_d"])
    records: List[SimpsonPartitionRecord] = []
    for i, rule in enumerate(rules):
        if not bool(res["valid"][i]):
            continue
        records.append(
            SimpsonPartitionRecord(
                rule=rule,
                support=float(res["support"][i]),
                beta_global=beta_d,
                beta_sub=float(res["beta_sub"][i]),
                beta_comp=float(res["beta_comp"][i]),
                se_sub=float(res["se_sub"][i]),
                se_comp=float(res["se_comp"][i]),
                beta_within=float(res["beta_within"][i]),
                beta_between=float(res["beta_between"][i]),
                w_sub=float(res["w_sub"][i]),
                w_comp=float(res["w_comp"][i]),
                w_between=float(res["w_between"][i]),
                is_two_sided_reversal=bool(res["is_rev"][i]),
                is_two_sided_shift=bool(res["is_shift"][i]),
                q_rev=float(res["q_rev"][i]),
                q_shift=float(res["q_shift"][i]),
                q_conv_sqrt=float(res["q_conv_sqrt"][i]),
            )
        )

    if rank_by == "q_rev":
        records.sort(key=lambda r: (-r.q_rev, -r.q_shift, -r.q_conv_sqrt))
    elif rank_by == "q_shift":
        records.sort(key=lambda r: (-r.q_shift, -r.q_rev, -r.q_conv_sqrt))
    elif rank_by == "q_conv_sqrt":
        records.sort(key=lambda r: -r.q_conv_sqrt)
    else:
        raise ValueError(f"Unknown rank_by='{rank_by}'")
    return records


def analyze_conventional_emm_signatures(
    x: np.ndarray,
    y: np.ndarray,
    pool: CandidatePool,
    top_k: int = 5,
    min_part_n: int = 10,
) -> Dict:
    """RQ1 analyzer: inspect conventional EMM (Q^sqrt) top-k list for Simpson signatures."""
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    res_all = compute_simpson_scores_vectorized(pool.masks, x, y, min_part_n=min_part_n, use_hc3=True)
    beta_d = float(res_all["beta_d"])
    order = np.argsort(-res_all["q_conv_sqrt"])

    rows = []
    rev_masks = []
    rev_cols = set()
    n_one_sided_flip = 0
    n_two_sided_rev = 0
    n_two_sided_shift = 0
    rank = 0
    for idx in order:
        if not bool(res_all["valid"][idx]):
            continue
        rank += 1
        rule = pool.rules[int(idx)]
        b_s = float(res_all["beta_sub"][idx])
        b_c = float(res_all["beta_comp"][idx])
        one_flip = (b_s * beta_d) < 0.0
        two_rev = bool(res_all["is_rev"][idx])
        two_shift = bool(res_all["is_shift"][idx])
        n_one_sided_flip += int(one_flip)
        n_two_sided_rev += int(two_rev)
        n_two_sided_shift += int(two_shift)
        if two_rev:
            rev_masks.append(pool.masks[int(idx)] > 0.5)
            rev_cols.update(rule.columns)
        rows.append({
            "rank": rank,
            "rule": rule.rule_id,
            "columns": list(rule.columns),
            "support": round(float(res_all["support"][idx]), 3),
            "beta_sub": round(b_s, 4),
            "beta_comp": round(b_c, 4),
            "q_conv_sqrt": round(float(res_all["q_conv_sqrt"][idx]), 4),
            "one_sided_flip": bool(one_flip),
            "two_sided_reversal": bool(two_rev),
            "two_sided_shift": bool(two_shift),
            "q_rev": round(float(res_all["q_rev"][idx]), 3),
            "q_shift": round(float(res_all["q_shift"][idx]), 3),
        })
        if rank >= top_k:
            break

    # Mean pairwise Jaccard (up to complement) among reversing rules in top-k
    jacc = []
    for i in range(len(rev_masks)):
        for j in range(i + 1, len(rev_masks)):
            m1, m2 = rev_masks[i], rev_masks[j]
            j_same = float(np.sum(m1 & m2)) / max(float(np.sum(m1 | m2)), 1.0)
            j_flip = float(np.sum(m1 & (~m2))) / max(float(np.sum(m1 | (~m2))), 1.0)
            jacc.append(max(j_same, j_flip))

    return {
        "beta_global": round(beta_d, 4),
        "top_k": top_k,
        "n_one_sided_flips": n_one_sided_flip,
        "n_two_sided_reversals": n_two_sided_rev,
        "n_two_sided_shifts": n_two_sided_shift,
        "n_distinct_reversing_attrs": len(rev_cols),
        "mean_reversing_partition_jaccard": round(float(np.mean(jacc)), 3) if jacc else 0.0,
        "top_rules": rows,
    }


def single_column_simpson_scan(
    df: pd.DataFrame,
    x: np.ndarray,
    y: np.ndarray,
    feature_cols: Sequence[str],
    min_stratum_n: int = 10,
) -> Dict:
    """Baseline: single-column multi-stratum Simpson reversal detector (Alipourfard-style).

    For each individual column C (categorical or tertile-binned numeric), checks whether
    the exposure-weighted average within-stratum slope (and majority of valid strata) reverses
    sign relative to beta_D, and computes min opposite-signed z across strata.
    """
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    xc, yc = x - x.mean(), y - y.mean()
    beta_d = float((xc @ yc) / max(float(xc @ xc), 1e-12))
    s_opp = -1.0 if beta_d > 0.0 else 1.0

    best_col = None
    best_min_z = 0.0
    best_rev_frac = 0.0
    per_col = []
    for col in feature_cols:
        ser = df[col]
        vals = ser.to_numpy()
        if (
            isinstance(ser.dtype, pd.CategoricalDtype)
            or pd.api.types.is_object_dtype(ser)
            or pd.api.types.is_string_dtype(ser)
            or len(pd.unique(ser.dropna())) <= 8
        ):
            strata = vals
        else:
            try:
                strata = pd.qcut(ser.astype(float), q=3, duplicates="drop").astype(str).to_numpy()
            except ValueError:
                continue

        uniq = [g for g in np.unique(strata) if np.sum(strata == g) >= min_stratum_n]
        if len(uniq) < 2:
            continue

        z_list = []
        rev_count = 0
        for g in uniq:
            m = strata == g
            xg, yg = x[m] - x[m].mean(), y[m] - y[m].mean()
            sxx = float(xg @ xg)
            if sxx <= 1e-10:
                continue
            bg = float((xg @ yg) / sxx)
            e = yg - bg * xg
            se = float(np.sqrt(max(float(e @ e) / max(len(xg) - 2, 1) / sxx, 1e-18)))
            z_opp = (s_opp * bg) / se
            z_list.append(z_opp)
            if s_opp * bg > 0.0:
                rev_count += 1

        if len(z_list) < 2:
            continue
        min_z = max(float(min(z_list)), 0.0)
        rev_frac = rev_count / len(z_list)
        per_col.append({"column": col, "min_z_rev": round(min_z, 3), "rev_frac": round(rev_frac, 3), "n_strata": len(z_list)})
        if min_z > best_min_z:
            best_min_z = min_z
            best_col = col
            best_rev_frac = rev_frac

    per_col.sort(key=lambda r: -r["min_z_rev"])
    return {
        "best_column": best_col,
        "best_min_z_rev": round(best_min_z, 4),
        "best_rev_frac": round(best_rev_frac, 3),
        "all_columns": per_col[:10],
    }


def calibrate_simpson_emm(
    x: np.ndarray,
    y: np.ndarray,
    pool: CandidatePool,
    metric: str = "q_rev",
    n_permutations: int = 199,
    min_part_n: int = 10,
    seed: int = 42,
    mode: str = "intersection_union",
) -> SimpsonCalibrationResult:
    """Fast vectorized global search permutation test for amalgamation paradoxes.

    Supports three calibration modes:
      - ``"residual"``: fixes X and permutes global OLS residuals r = Y - (alpha + beta_D X),
        testing H_{0,Y|X}: (Y - beta X) _|_ W (valid under arbitrary exposure imbalance).
      - ``"exposure"``: fixes global OLS residuals r = Y - (alpha + beta_D X) (preserving any
        arbitrary group intercept structure f(W)), permutes X* = X_pi, and reconstructs
        Y* = r + my + beta_D (X* - mx), testing H_{0,X}: X _|_ W (valid under arbitrary
        group intercept shifts with balanced exposure).
      - ``"intersection_union"`` (default for Q_Rev / Q_Shift): evaluates both branches and
        returns Berger's Intersection-Union Test p-value p_amalg = max(p_resid, p_exp),
        controlling Type-I error across the composite no-amalgamation null
        H_0 = {X _|_ W} U {(Y - beta X) _|_ W}.
    """
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    _, masks = deduplicate_complement_partitions(pool)
    if masks.shape[0] == 0:
        return SimpsonCalibrationResult(metric, 0.0, 1.0, 0.0, 0.0, n_permutations, 0, 1.0, 1.0, mode)

    obs_res = compute_simpson_scores_vectorized(masks, x, y, min_part_n=min_part_n, use_hc3=False)
    if metric not in ("q_rev", "q_shift", "q_conv_sqrt"):
        raise ValueError(f"Unsupported metric='{metric}'")
    if mode not in ("intersection_union", "residual", "exposure"):
        raise ValueError(f"Unsupported mode='{mode}'")
    obs_max = float(np.max(obs_res[metric]))

    # Fit global linear model Y = my + beta_D * (X - mx) + resid
    n = len(x)
    mx, my = float(x.mean()), float(y.mean())
    xc, yc = x - mx, y - my
    beta_d = float((xc @ yc) / max(float(xc @ xc), 1e-12))
    y_hat = my + beta_d * xc
    resid = y - y_hat

    p_resid = 1.0
    p_exp = 1.0
    null_means: List[float] = []
    null_q95s: List[float] = []

    if mode in ("residual", "intersection_union"):
        rng_r = np.random.default_rng(seed)
        null_r = np.empty(n_permutations, dtype=np.float64)
        for b in range(n_permutations):
            y_b = y_hat + resid[rng_r.permutation(n)]
            res_b = compute_simpson_scores_vectorized(masks, x, y_b, min_part_n=min_part_n, use_hc3=False)
            null_r[b] = float(np.max(res_b[metric]))
        p_resid = float((1 + int(np.sum(null_r >= obs_max - 1e-12))) / (n_permutations + 1))
        null_means.append(float(np.mean(null_r)))
        null_q95s.append(float(np.quantile(null_r, 0.95)))

    if mode in ("exposure", "intersection_union"):
        rng_e = np.random.default_rng(seed + 1_000_003)
        null_e = np.empty(n_permutations, dtype=np.float64)
        for b in range(n_permutations):
            x_b = x[rng_e.permutation(n)]
            y_b = resid + my + beta_d * (x_b - mx)
            res_b = compute_simpson_scores_vectorized(masks, x_b, y_b, min_part_n=min_part_n, use_hc3=False)
            null_e[b] = float(np.max(res_b[metric]))
        p_exp = float((1 + int(np.sum(null_e >= obs_max - 1e-12))) / (n_permutations + 1))
        null_means.append(float(np.mean(null_e)))
        null_q95s.append(float(np.quantile(null_e, 0.95)))

    if mode == "residual":
        p_val = p_resid
    elif mode == "exposure":
        p_val = p_exp
    else:
        p_val = max(p_resid, p_exp)

    return SimpsonCalibrationResult(
        metric=metric,
        observed_max=obs_max,
        p_value=p_val,
        null_mean=max(null_means) if null_means else 0.0,
        null_q95=max(null_q95s) if null_q95s else 0.0,
        n_permutations=n_permutations,
        n_partitions_tested=int(masks.shape[0]),
        p_resid=p_resid,
        p_exp=p_exp,
        mode=mode,
    )


def diagnose_simpson_emm(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    feature_cols: Optional[Sequence[str]] = None,
    max_depth: int = 2,
    min_support: float = 0.08,
    min_part_n: int = 10,
    n_permutations: int = 199,
    top_k: int = 5,
    seed: int = 42,
    max_candidates: Optional[int] = 10000,
) -> Dict:
    """High-level one-call diagnostic for Simpson's and amalgamation paradoxes.

    Parameters
    ----------
    df : pd.DataFrame
        Input tabular dataset (rows with missing values in x_col, y_col, or feature_cols
        are dropped automatically).
    x_col, y_col : str
        Numeric exposure (X) and outcome (Y) column names.
    feature_cols : sequence of str, optional
        Candidate descriptive columns to search. Defaults to all columns except x_col and y_col.
    max_depth : int, default=2
        Maximum number of features per rule / conjunction depth (any integer >= 1, e.g. 1, 2, 3, 4).
    min_support : float, default=0.08
        Minimum subgroup support fraction in (0, 0.5).
    n_permutations : int, default=199
        Permutations per branch for the Intersection-Union calibration test p_amalg.
    top_k : int, default=5
        Number of top partitions to return per measure.
    seed : int, default=42
        Random seed for reproducible permutation calibration.
    max_candidates : int, optional, default=10000
        Safety cap on candidate rules generated for deeper searches (pass None for unlimited).
    """
    cols = list(feature_cols) if feature_cols is not None else [c for c in df.columns if c not in (x_col, y_col)]
    sub = df[[x_col, y_col] + cols].dropna().reset_index(drop=True)
    x = sub[x_col].to_numpy(dtype=np.float64)
    y = sub[y_col].to_numpy(dtype=np.float64)

    pool = build_candidate_pool(
        sub, cols, max_depth=max_depth, min_support=min_support, max_candidates=max_candidates
    )
    top_rev = score_simpson_emm(x, y, pool, rank_by="q_rev", min_part_n=min_part_n, use_hc3=True)
    top_shift = score_simpson_emm(x, y, pool, rank_by="q_shift", min_part_n=min_part_n, use_hc3=True)
    conv_sig = analyze_conventional_emm_signatures(x, y, pool, top_k=top_k, min_part_n=min_part_n)

    cal_rev = calibrate_simpson_emm(x, y, pool, metric="q_rev", n_permutations=n_permutations, min_part_n=min_part_n, seed=seed)
    cal_shift = calibrate_simpson_emm(x, y, pool, metric="q_shift", n_permutations=n_permutations, min_part_n=min_part_n, seed=seed)

    xc, yc = x - x.mean(), y - y.mean()
    beta_global = float((xc @ yc) / max(float(xc @ xc), 1e-12))

    if cal_rev.p_value <= 0.05 and top_rev and top_rev[0].q_rev > 0:
        status = "SIMPSON_REVERSAL_ALERT"
    elif cal_shift.p_value <= 0.05 and top_shift and top_shift[0].q_shift > 0:
        status = "AMALGAMATION_SHIFT_ALERT"
    else:
        status = "NO_ALERT"

    return {
        "status": status,
        "n": int(len(sub)),
        "x_col": x_col,
        "y_col": y_col,
        "feature_cols": cols,
        "beta_global": beta_global,
        "n_partitions_tested": cal_shift.n_partitions_tested,
        "cal_q_rev": cal_rev,
        "cal_q_shift": cal_shift,
        "top_q_rev": top_rev[:top_k],
        "top_q_shift": top_shift[:top_k],
        "conventional_emm": conv_sig,
    }
