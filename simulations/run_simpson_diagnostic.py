"""Comprehensive v2 benchmark suite for simpson-emm:
'When the Whole Disagrees with Its Parts: Exceptional Model Mining as a Diagnostic for Simpson's Paradox'

Features:
  - 1,000 cohorts per primary synthetic regime (exact Clopper-Pearson 95% CIs)
  - Published EMM baselines: Leman et al. (2008) slope-difference test, Duivesteijn et al. (2012)
    Cook's distance, and a calibrated K-way column & column-pair stratified scan
  - Critical stress tests: crossed (exposure + intercept) nulls at n=400 and n=2000,
    zero-within-group-slope spurious pooled trend, K=12 & K=20 multi-level categorical confounders,
    continuous-threshold depth-2 conjunctions, and logistic binary-outcome misspecification
  - Uniform pre-specified search configuration across ALL 6 real-world datasets (B=999, depth<=2),
    including biological-zero missing recoding on Pima Diabetes and reproducible 18-specialty EHR audit
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
from pathlib import Path
import time
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from scipy.stats import beta as beta_dist
from sklearn.datasets import load_iris

from simpson_emm import (
    DiagnosticConfig,
    build_column_stratified_pool,
    build_partition_pool,
    cross_fit_double_residualize,
    diagnose_simpson_emm,
    evaluate_cooks_emm,
    evaluate_leman_emm,
    evaluate_partition_pool,
    rank_records,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
OUT_DIR = ROOT_DIR / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def cp_ci(k: int, n: int, alpha: float = 0.05) -> List[float]:
    lo = 0.0 if k == 0 else float(beta_dist.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k == n else float(beta_dist.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return [round(100.0 * lo, 1), round(100.0 * hi, 1)]


def _noise_cols(rng: np.random.Generator, n: int, n_bin: int = 4, n_num: int = 3) -> Dict:
    d = {f"bin_{j}": rng.binomial(1, 0.45, n) for j in range(n_bin)}
    d.update({f"num_{j}": rng.normal(0.0, 1.0, n) for j in range(n_num)})
    return d


# ==================== SYNTHETIC GENERATORS ====================

def _gen_linear_null(seed: int, beta0: float = 0.8, n: int = 400, n_noise: int = 8):
    rng = np.random.default_rng(seed)
    x = rng.normal(0.0, 1.2, n)
    y = 1.0 + beta0 * x + rng.normal(0.0, 1.0, n)
    df = pd.DataFrame(_noise_cols(rng, n, n_bin=n_noise // 2, n_num=n_noise - n_noise // 2))
    return df, x, y, list(df.columns), None


def _gen_pure_intercept_null(seed: int, delta: float = 4.0, n: int = 400):
    rng = np.random.default_rng(seed)
    g = rng.binomial(1, 0.50, n)
    x = rng.normal(0.0, 1.0, n)
    y = 1.0 + delta * g + 0.80 * x + rng.normal(0.0, 1.0, n)
    df = pd.DataFrame({"grp_int": g, **_noise_cols(rng, n)})
    return df, x, y, list(df.columns), None


def _gen_pure_exposure_null(seed: int, mu: float = 3.0, n: int = 400):
    rng = np.random.default_rng(seed)
    g = rng.binomial(1, 0.50, n)
    x = mu * g + rng.normal(0.0, 1.0, n)
    y = 1.0 + 0.80 * x + rng.normal(0.0, 1.0, n)
    df = pd.DataFrame({"grp_exp": g, **_noise_cols(rng, n)})
    return df, x, y, list(df.columns), None


def _gen_crossed_null(seed: int, mu: float = 1.0, delta: float = 1.0, n: int = 400):
    """Independent exposure-shifting and intercept-shifting covariates; zero population amalgamation paradox."""
    rng = np.random.default_rng(seed)
    a = rng.binomial(1, 0.50, n)
    b = rng.binomial(1, 0.50, n)
    x = mu * a + rng.normal(0.0, 1.0, n)
    y = 1.0 + delta * b + 0.80 * x + rng.normal(0.0, 1.0, n)
    df = pd.DataFrame({"grp_exp": a, "grp_int": b, **_noise_cols(rng, n)})
    return df, x, y, list(df.columns), None


def _gen_ordinary_effect_mod(seed: int, n: int = 400):
    rng = np.random.default_rng(seed)
    mod = rng.binomial(1, 0.40, n)
    x = rng.normal(0.0, 1.1, n)
    y = 1.0 + (0.2 + 1.6 * mod) * x + rng.normal(0.0, 0.8, n)
    df = pd.DataFrame({"effect_mod": mod, **_noise_cols(rng, n)})
    return df, x, y, list(df.columns), None


def _gen_zero_within_slope(seed: int, n: int = 400):
    """Strong confounding with true within-group slopes == 0.0 (spurious pooled trend, NOT a sign reversal)."""
    rng = np.random.default_rng(seed)
    g = rng.binomial(1, 0.50, n)
    x = 2.5 * g + rng.normal(0.0, 0.8, n)
    y = 4.0 * g + 0.0 * x + rng.normal(0.0, 1.0, n)
    df = pd.DataFrame({"site": np.where(g == 1, "G1", "G0"), **_noise_cols(rng, n)})
    return df, x, y, list(df.columns), {"site"}


def _gen_k_group_simpson(seed: int, k_groups: int = 3, rho: float = 1.5, n: int = 360):
    rng = np.random.default_rng(seed)
    n_adj = (n // k_groups) * k_groups
    g = np.repeat(np.arange(k_groups), n_adj // k_groups)
    mu_x = np.linspace(-1.6, 1.6, k_groups) * rho
    alpha_g = np.linspace(3.2, -3.2, k_groups) * rho
    x = mu_x[g] + rng.normal(0.0, 0.75, n_adj)
    y = alpha_g[g] + 0.90 * x + rng.normal(0.0, 0.85, n_adj)
    df = pd.DataFrame({"site": [f"S{k}" for k in g], **_noise_cols(rng, n_adj)})
    return df, x, y, list(df.columns), {"site"}


def _gen_hidden_proxies(seed: int, n: int = 360):
    rng = np.random.default_rng(seed)
    g = np.repeat([0, 1], n // 2)
    x = np.array([-2.2, 2.2])[g] + rng.normal(0.0, 0.85, n)
    y = np.array([4.5, -4.5])[g] + 0.90 * x + rng.normal(0.0, 0.85, n)
    p_bin = np.where(rng.random(n) < 0.82, g, 1 - g)
    p_num = g + rng.normal(0.0, 0.65, n)
    df = pd.DataFrame({"proxy_bin": p_bin, "proxy_num": p_num, **_noise_cols(rng, n, n_bin=4, n_num=2)})
    return df, x, y, list(df.columns), None


def _gen_composite_conjunction(seed: int, n: int = 400):
    rng = np.random.default_rng(seed)
    a1 = rng.binomial(1, 0.65, n)
    a2 = rng.binomial(1, 0.65, n)
    z = (a1 == 1) & (a2 == 1)
    x = np.where(z, 2.5, -2.5) + rng.normal(0.0, 0.85, n)
    y = np.where(z, -5.0, 5.0) + 0.95 * x + rng.normal(0.0, 0.85, n)
    df = pd.DataFrame({"a1": a1, "a2": a2, **_noise_cols(rng, n, n_bin=4, n_num=2)})
    return df, x, y, list(df.columns), {"a1", "a2"}


def _gen_continuous_conjunction(seed: int, n: int = 400):
    """Continuous-threshold conjunction Z* = (c1 > 0.0) AND (c2 > 0.0) (25% quadrant).
    Highlights symbolic 2x2 predicate cross-classification vs 3x3 tertile column-pair scan!"""
    rng = np.random.default_rng(seed)
    c1 = rng.normal(0.0, 1.0, n)
    c2 = rng.normal(0.0, 1.0, n)
    z = (c1 > 0.0) & (c2 > 0.0)
    x = np.where(z, 2.0, -0.7) + rng.normal(0.0, 0.85, n)
    y = np.where(z, -4.0, 1.4) + 0.90 * x + rng.normal(0.0, 0.85, n)
    df = pd.DataFrame({"c1": c1, "c2": c2, **_noise_cols(rng, n, n_bin=3, n_num=3)})
    return df, x, y, list(df.columns), {"c1", "c2"}


def _gen_collider_trap(seed: int, n: int = 400):
    rng = np.random.default_rng(seed)
    x = rng.normal(0.0, 1.0, n)
    y = 0.50 * x + rng.normal(0.0, 0.80, n)
    z_col = (1.6 * x + 1.6 * y + rng.normal(0.0, 0.35, n) > 0.0).astype(int)
    df = pd.DataFrame({"collider_z": z_col, **_noise_cols(rng, n, n_bin=4, n_num=2)})
    return df, x, y, list(df.columns), {"collider_z"}


def _gen_logistic_misspec(seed: int, n: int = 400, r_xz: float = 0.71):
    """Binary logistic outcome depending ONLY on X (no confounding), with covariate Z correlated with X."""
    rng = np.random.default_rng(seed)
    x = rng.normal(0.0, 1.2, n)
    z = r_xz * (x / 1.2) + np.sqrt(1.0 - r_xz ** 2) * rng.normal(0.0, 1.0, n)
    prob = 1.0 / (1.0 + np.exp(-1.5 * x))
    y = rng.binomial(1, prob, n).astype(float)
    df = pd.DataFrame({"corr_cov": z, **_noise_cols(rng, n, n_bin=3, n_num=2)})
    return df, x, y, list(df.columns), None


def _eval_regime(
    name: str,
    gen_fn,
    n_cohorts: int = 1000,
    cooks_cohorts: int = 200,
    n_boot: int = 199,
    min_support: float = 0.10,
    seed_offset: int = 0,
) -> Dict:
    cfg = DiagnosticConfig(max_depth=2, min_support=min_support, n_bootstrap=n_boot, alpha=0.05)
    counts = {
        "emm_amalg": 0,
        "emm_reversal": 0,
        "colpair_amalg": 0,
        "colpair_reversal": 0,
        "leman_p05": 0,
        "leman_top5_rev": 0,
        "cooks_p05": 0,
    }
    rank1_target = {"emm_shift": 0, "colpair_shift": 0}
    mean_bd = []
    mean_parts = []
    mean_colpair_parts = []

    for i in range(n_cohorts):
        seed = seed_offset + i
        df, x, y, cols, target_cols = gen_fn(seed)
        xc, yc = x - x.mean(), y - y.mean()
        mean_bd.append(float((xc @ yc) / max(float(xc @ xc), 1e-12)))

        # 1. Unified simpson-emm v2
        pool = build_partition_pool(df, cols, config=cfg)
        recs, cal = evaluate_partition_pool(x, y, pool, n_bootstrap=n_boot, seed=seed + 10000)
        mean_parts.append(cal.n_partitions_valid)
        is_am = cal.p_amalg <= 0.05 and cal.observed_max_shift > 0.0
        is_rv = is_am and cal.p_rev_confirm <= 0.05 and cal.observed_max_rev > 0.0
        counts["emm_amalg"] += int(is_am)
        counts["emm_reversal"] += int(is_rv)
        if target_cols and recs:
            top = rank_records(recs, "q_shift")[0]
            if top.q_shift > 0 and set(top.rule.columns) == target_cols:
                rank1_target["emm_shift"] += 1

        # 2. Strong competitor: calibrated K-way column & column-pair stratified scan
        cpool = build_column_stratified_pool(df, cols, max_depth=2, config=cfg)
        crecs, ccal = evaluate_partition_pool(x, y, cpool, n_bootstrap=n_boot, seed=seed + 20000)
        mean_colpair_parts.append(ccal.n_partitions_valid)
        c_am = ccal.p_amalg <= 0.05 and ccal.observed_max_shift > 0.0
        c_rv = c_am and ccal.p_rev_confirm <= 0.05 and ccal.observed_max_rev > 0.0
        counts["colpair_amalg"] += int(c_am)
        counts["colpair_reversal"] += int(c_rv)
        if target_cols and crecs:
            ctop = rank_records(crecs, "q_shift")[0]
            if ctop.q_shift > 0 and set(ctop.rule.columns) == target_cols:
                rank1_target["colpair_shift"] += 1

        # 3. Published baseline: Leman et al. (2008) slope-difference EMM
        lem = evaluate_leman_emm(x, y, pool, n_bootstrap=n_boot, seed=seed + 30000)
        counts["leman_p05"] += int(lem["p_value"] <= 0.05)
        counts["leman_top5_rev"] += int(lem["top5_has_rev"])

        # 4. Published baseline: Duivesteijn et al. (2012) Cook's distance EMM (first cooks_cohorts)
        if i < cooks_cohorts:
            ck = evaluate_cooks_emm(x, y, pool, n_permutations=99, seed=seed + 40000)
            counts["cooks_p05"] += int(ck["p_value"] <= 0.05)

    c_den = min(cooks_cohorts, n_cohorts)
    rates = {k: round(100.0 * v / (c_den if k == "cooks_p05" else n_cohorts), 1) for k, v in counts.items()}
    cis = {k: cp_ci(v, c_den if k == "cooks_p05" else n_cohorts) for k, v in counts.items()}
    return {
        "regime": name,
        "n_cohorts": n_cohorts,
        "cooks_cohorts": c_den,
        "mean_beta_global": round(float(np.mean(mean_bd)), 3),
        "mean_partitions_emm": round(float(np.mean(mean_parts)), 1),
        "mean_partitions_colpair": round(float(np.mean(mean_colpair_parts)), 1),
        "counts": counts,
        "rates_pct": rates,
        "ci_95_pct": cis,
        "target_rank1_pct": {k: round(100.0 * v / n_cohorts, 1) for k, v in rank1_target.items()},
    }


def _run_regime_task(task: Tuple) -> Tuple[str, Dict, float]:
    name, spec, n_coh, n_ck, off = task
    t0 = time.time()
    kind, kw = spec
    gen_map = {
        "linear_null": _gen_linear_null,
        "intercept_null": _gen_pure_intercept_null,
        "exposure_null": _gen_pure_exposure_null,
        "crossed_null": _gen_crossed_null,
        "effect_mod": _gen_ordinary_effect_mod,
        "zero_within": _gen_zero_within_slope,
        "k_group": _gen_k_group_simpson,
        "hidden_proxies": _gen_hidden_proxies,
        "composite_conj": _gen_composite_conjunction,
        "continuous_conj": _gen_continuous_conjunction,
        "collider": _gen_collider_trap,
        "logistic_misspec": _gen_logistic_misspec,
    }
    fn = lambda s, _f=gen_map[kind], _kw=kw: _f(s, **_kw)
    res = _eval_regime(name, fn, n_cohorts=n_coh, cooks_cohorts=n_ck, n_boot=199, seed_offset=off)
    return name, res, time.time() - t0


def run_synthetic_suite() -> Dict:
    tasks = [
        # Null & Non-Amalgamation Regimes (1,000 cohorts each; 300 at n=2000)
        ("S1_linear_null_b08", ("linear_null", {"beta0": 0.8}), 1000, 200, 1000),
        ("S2_weak_slope_null_b005", ("linear_null", {"beta0": 0.05}), 1000, 200, 2000),
        ("S2b_intercept_null_d4", ("intercept_null", {"delta": 4.0}), 1000, 200, 3000),
        ("S2c_exposure_null_m3", ("exposure_null", {"mu": 3.0}), 1000, 200, 4000),
        ("S2d_crossed_null_1_1", ("crossed_null", {"mu": 1.0, "delta": 1.0, "n": 400}), 1000, 200, 5000),
        ("S2e_crossed_null_3_4", ("crossed_null", {"mu": 3.0, "delta": 4.0, "n": 400}), 1000, 200, 6000),
        ("S2f_crossed_null_n2000", ("crossed_null", {"mu": 1.0, "delta": 1.0, "n": 2000}), 300, 100, 7000),
        ("S3_ordinary_effect_mod", ("effect_mod", {}), 1000, 200, 8000),
        # True Amalgamation & Reversal Regimes
        ("S4_zero_within_spurious", ("zero_within", {}), 1000, 200, 9000),
        ("S5a_3group_weak_rho05", ("k_group", {"k_groups": 3, "rho": 0.5, "n": 360}), 500, 150, 10000),
        ("S5b_3group_mod_rho10", ("k_group", {"k_groups": 3, "rho": 1.0, "n": 360}), 500, 150, 11000),
        ("S5c_3group_strong_rho15", ("k_group", {"k_groups": 3, "rho": 1.5, "n": 360}), 500, 150, 12000),
        ("S5d_3group_vstrong_rho20", ("k_group", {"k_groups": 3, "rho": 2.0, "n": 360}), 500, 150, 13000),
        ("S6a_k12_multilevel", ("k_group", {"k_groups": 12, "rho": 1.5, "n": 480}), 500, 100, 14000),
        ("S6b_k20_multilevel", ("k_group", {"k_groups": 20, "rho": 1.5, "n": 600}), 500, 100, 15000),
        ("S7_hidden_proxies", ("hidden_proxies", {}), 1000, 200, 16000),
        ("S8_composite_conjunction", ("composite_conj", {}), 1000, 200, 17000),
        ("S8b_continuous_conjunction", ("continuous_conj", {}), 1000, 200, 18000),
        # Causal & Functional-Form Boundaries
        ("S9_collider_trap", ("collider", {}), 500, 150, 19000),
        ("S10_logistic_misspec_r07", ("logistic_misspec", {"n": 400, "r_xz": 0.71}), 500, 150, 20000),
        # S11 Search-space scaling sweep (200 cohorts each)
        ("S11_p_4", ("linear_null", {"beta0": 0.05, "n": 360, "n_noise": 4}), 200, 50, 32000),
        ("S11_p_10", ("linear_null", {"beta0": 0.05, "n": 360, "n_noise": 10}), 200, 50, 35000),
        ("S11_p_20", ("linear_null", {"beta0": 0.05, "n": 360, "n_noise": 20}), 200, 50, 40000),
        ("S11_p_32", ("linear_null", {"beta0": 0.05, "n": 360, "n_noise": 32}), 200, 50, 46000),
    ]

    print(f"  Executing {len(tasks)} synthetic regimes sequentially (exact deterministic order)...", flush=True)
    raw_out: Dict[str, Dict] = {}
    for t in tasks:
        name, res, dt = _run_regime_task(t)
        raw_out[name] = res
        r = res["rates_pct"]
        print(
            f"    [{name:26s}] {dt:5.1f}s | M={res['mean_partitions_emm']:6.0f} | "
            f"EMM Amalg={r['emm_amalg']:5.1f}% Rev={r['emm_reversal']:5.1f}% | "
            f"ColPair={r['colpair_amalg']:5.1f}% | Leman={r['leman_p05']:5.1f}% | Cook={r['cooks_p05']:5.1f}%",
            flush=True,
        )

    # Preserve deterministic key order
    results = {}
    sweep = {}
    for name, _, _, _, _ in tasks:
        if name.startswith("S11_p_"):
            sweep[name.replace("S11_", "")] = raw_out[name]
        else:
            results[name] = raw_out[name]
    results["S11_search_space_sweep"] = sweep
    return results


# ==================== UNIFORM REAL-WORLD SUITE ====================

def _run_real_dataset(
    name: str,
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    feature_cols: List[str],
    cfg: DiagnosticConfig,
) -> Dict:
    res = diagnose_simpson_emm(df, x_col, y_col, feature_cols=feature_cols, config=cfg, top_k=5)
    sub = df[[x_col, y_col] + feature_cols].dropna().reset_index(drop=True)
    x = sub[x_col].to_numpy(dtype=np.float64)
    y = sub[y_col].to_numpy(dtype=np.float64)

    pool = build_partition_pool(sub, feature_cols, config=cfg)
    lem = evaluate_leman_emm(x, y, pool, n_bootstrap=cfg.n_bootstrap, seed=cfg.seed)
    cpool = build_column_stratified_pool(sub, feature_cols, max_depth=cfg.max_depth, config=cfg)
    crecs, ccal = evaluate_partition_pool(x, y, cpool, n_bootstrap=cfg.n_bootstrap, seed=cfg.seed)
    ctop = rank_records(crecs, "q_shift")[:3]

    def _fmt(recs):
        return [
            {
                "rule": r.rule.rule_id,
                "kind": r.rule.kind,
                "depth": r.rule.depth,
                "n_strata": r.n_valid_strata,
                "equivalent_rules": list(r.rule.equivalent_rules),
                "beta_within": round(r.beta_within, 4),
                "slope_shift": round(r.slope_shift, 4),
                "ci95_shift": [round(r.ci95_shift[0], 4), round(r.ci95_shift[1], 4)],
                "rel_slope_shift_pct": round(100.0 * r.rel_slope_shift, 1),
                "w_between": round(r.w_between, 3),
                "min_stratum_slope": round(r.min_stratum_slope, 4),
                "max_stratum_slope": round(r.max_stratum_slope, 4),
                "is_amalgamation": r.is_amalgamation,
                "is_reversal": r.is_reversal,
                "q_shift": round(r.q_shift, 3),
                "q_rev": round(r.q_rev, 3),
                "p_rev_confirm": round(r.p_rev_confirm, 4),
            }
            for r in recs
        ]

    cal = res["calibration"]
    return {
        "dataset": name,
        "status": res["status"],
        "n_input": res["n_input"],
        "n": res["n"],
        "n_dropped": res["n_dropped"],
        "warnings": res["warnings"],
        "beta_global": round(cal.beta_global, 4),
        "se_global_hc3": round(cal.se_global_hc3, 4),
        "p_global": round(cal.p_global, 4),
        "n_partitions_emm": cal.n_partitions_valid,
        "max_q_shift": round(cal.observed_max_shift, 3),
        "p_amalg": round(cal.p_amalg, 4),
        "p_amalg_is_floor": cal.p_amalg_is_floor,
        "null_q95": round(cal.null_q95, 3),
        "max_q_rev": round(cal.observed_max_rev, 3),
        "p_rev_confirm": round(cal.p_rev_confirm, 4),
        "top_q_shift": _fmt(res["top_q_shift"]),
        "top_q_rev": _fmt(res["top_q_rev"]),
        "leman_max_z": round(lem["max_score"], 3),
        "leman_p": round(lem["p_value"], 4),
        "leman_top5_has_rev": lem["top5_has_rev"],
        "colpair_max_q_shift": round(ccal.observed_max_shift, 3),
        "colpair_p_amalg": round(ccal.p_amalg, 4),
        "colpair_top": _fmt(ctop),
    }


def _load_ehr_df(max_n: int = 8000, seed: int = 42) -> Optional[Tuple[pd.DataFrame, List[str]]]:
    csv_path = DATA_DIR / "diabetes_130_us_hospitals.csv"
    if not csv_path.exists():
        return None
    raw = pd.read_csv(csv_path, low_memory=False)
    df = raw.drop_duplicates(subset=["patient_nbr"], keep="first").copy()
    df = df[
        (df["medical_specialty"] != "?")
        & (df["race"] != "?")
        & (df["gender"].isin(["Male", "Female"]))
    ].copy()
    spec_counts = df["medical_specialty"].value_counts()
    top_specs = spec_counts[spec_counts >= 200].index.tolist()
    df = df[df["medical_specialty"].isin(top_specs)].copy()
    df = df.sample(min(max_n, len(df)), random_state=seed).reset_index(drop=True)
    age_map = {f"[{10*k}-{10*(k+1)})": 10 * k + 5 for k in range(10)}
    df["age_num"] = df["age"].map(age_map).astype(float)
    df["a1c_tested"] = (df["A1Cresult"].notna() & (df["A1Cresult"].astype(str) != "None")).astype(int)
    df["a1c_high"] = (df["A1Cresult"].astype(str) == ">8").astype(int)
    df["glu_tested"] = (df["max_glu_serum"].notna() & (df["max_glu_serum"].astype(str) != "None")).astype(int)
    df["insulin_changed"] = df["insulin"].isin(["Up", "Down"]).astype(int)
    df["insulin_any"] = (df["insulin"] != "No").astype(int)
    df["med_changed"] = (df["change"] == "Ch").astype(int)
    df["on_metformin"] = (df["metformin"] != "No").astype(int)
    df["on_diabetes_med"] = (df["diabetesMed"] == "Yes").astype(int)
    df["emergency_admit"] = (df["admission_type_id"] == 1).astype(int)
    df["prior_inpatient"] = (df["number_inpatient"] > 0).astype(int)
    df["high_diag_burden"] = (df["number_diagnoses"] >= 8).astype(int)
    # Include medical_specialty (18 levels) so native K-way categorical evaluation reproduces the 18-specialty shift!
    feat_cols = [
        "medical_specialty", "age_num", "race", "gender", "emergency_admit",
        "prior_inpatient", "high_diag_burden", "a1c_tested", "a1c_high",
        "glu_tested", "insulin_changed", "insulin_any", "med_changed",
        "on_metformin", "on_diabetes_med",
    ]
    return df, feat_cols


def run_real_suite() -> Dict:
    # UNIFORM pre-specified configuration across ALL 6 real-world datasets!
    cfg = DiagnosticConfig(
        max_depth=2,
        min_support=0.08,
        min_stratum_n=10,
        quantiles=(0.33, 0.50, 0.67),
        n_bootstrap=999,
        alpha=0.05,
        seed=42,
    )
    out = {"uniform_config": cfg.to_dict()}

    # 1. Palmer Penguins (visible, hidden species, post-5-fold-cross-fitted-REML)
    print("  [Real 1/6] Palmer Penguins (visible, hidden species, post-REML)...", flush=True)
    pg = pd.read_csv(DATA_DIR / "penguins.csv")
    out["penguins_visible"] = _run_real_dataset(
        "Palmer Penguins (species visible)", pg, "bill_length_mm", "bill_depth_mm",
        ["species", "island", "sex", "flipper_length_mm", "body_mass_g"], cfg
    )
    out["penguins_hidden_species"] = _run_real_dataset(
        "Palmer Penguins (species hidden)", pg, "bill_length_mm", "bill_depth_mm",
        ["island", "sex", "flipper_length_mm", "body_mass_g"], cfg
    )
    pg_clean = pg.dropna().reset_index(drop=True)
    fit_sp = cross_fit_double_residualize(
        pg_clean["bill_length_mm"].to_numpy(float),
        pg_clean["bill_depth_mm"].to_numpy(float),
        groups=pg_clean["species"].to_numpy(),
        n_splits=5,
        random_state=42,
    )
    pg_post = pg_clean.assign(x_tilde=fit_sp.x_tilde, y_tilde=fit_sp.y_tilde)
    out["penguins_post_species_reml"] = _run_real_dataset(
        "Palmer Penguins (post 5-fold REML species adjustment)", pg_post, "x_tilde", "y_tilde",
        ["island", "sex", "flipper_length_mm", "body_mass_g"], cfg
    )

    # 2. Fisher's Iris (visible & hidden species)
    print("  [Real 2/6] Fisher's Iris (visible & hidden species)...", flush=True)
    iris_b = load_iris(as_frame=True)
    ir = iris_b.frame.copy()
    ir["species"] = ir["target"].map(dict(enumerate(iris_b.target_names)))
    ir = ir.rename(columns={
        "sepal length (cm)": "sepal_length",
        "sepal width (cm)": "sepal_width",
        "petal length (cm)": "petal_length",
        "petal width (cm)": "petal_width",
    })
    out["iris_visible"] = _run_real_dataset(
        "Fisher's Iris (species visible)", ir, "sepal_length", "sepal_width",
        ["species", "petal_length", "petal_width"], cfg
    )
    out["iris_hidden_species"] = _run_real_dataset(
        "Fisher's Iris (species hidden)", ir, "sepal_length", "sepal_width",
        ["petal_length", "petal_width"], cfg
    )

    # 3. Statlog Heart (heart_disease ~ max_hr)
    print("  [Real 3/6] Statlog Heart...", flush=True)
    ht = pd.read_csv(DATA_DIR / "statlog_heart.csv")
    ht_cols = list(ht.columns)
    y_col = ht_cols[-1]
    x_col = "maximum_heart_rate_achieved" if "maximum_heart_rate_achieved" in ht.columns else ht_cols[7]
    ht["y_hd"] = (ht[y_col].astype(str).isin(["present", "2", "1"])).astype(float)
    feat_ht = [c for c in ht_cols if c not in (x_col, y_col)]
    out["statlog_heart"] = _run_real_dataset(
        "Statlog Heart (heart_disease ~ max_hr)", ht, x_col, "y_hd", feat_ht, cfg
    )

    # 4. Pima Diabetes (with biological-zero missing values recoded as NaN!)
    print("  [Real 4/6] Pima Diabetes (zeros in plas/pres/skin/insu/mass recoded as NaN)...", flush=True)
    pi = pd.read_csv(DATA_DIR / "pima_diabetes.csv").copy()
    for zcol in ["plas", "pres", "skin", "insu", "mass"]:
        pi.loc[pi[zcol] == 0, zcol] = np.nan
    pi["y_diab"] = (pi["class"] == "tested_positive").astype(float)
    out["pima_diabetes"] = _run_real_dataset(
        "Pima Diabetes (diabetes ~ glucose, clean complete cases)", pi, "plas", "y_diab",
        ["age", "pedi", "preg", "mass", "pres", "skin", "insu"], cfg
    )

    # 5. Adult Income (high_income ~ educ_num, uniform depth <= 2!)
    print("  [Real 5/6] Adult Income (uniform depth<=2)...", flush=True)
    adult_path = DATA_DIR / "adult_income.csv"
    if adult_path.exists():
        ad = pd.read_csv(adult_path).replace("?", np.nan).dropna().reset_index(drop=True)
        ad["y_high"] = (ad["class"].str.strip().isin([">50K", ">50K."])).astype(float)
        ad = pd.concat(
            [g.sample(int(4000 * len(g) / len(ad)), random_state=42) for _, g in ad.groupby("class")],
            ignore_index=True,
        )
        out["adult_income"] = _run_real_dataset(
            "Adult Income (high_income ~ educ_num)", ad, "education-num", "y_high",
            ["age", "sex", "race", "marital-status", "workclass", "hours-per-week", "occupation"], cfg
        )
    else:
        print("    (Skipped Adult Income: run `python data/fetch_real_data.py`)", flush=True)

    # 6. UCI Diabetes 130-US Hospitals EHR (LOS ~ Procedures, including 18-level medical_specialty!)
    print("  [Real 6/6] UCI Diabetes 130-US EHR (LOS ~ Procedures, incl. 18 specialties, depth<=2)...", flush=True)
    ehr_loaded = _load_ehr_df(max_n=8000, seed=42)
    if ehr_loaded is not None:
        df_ehr, ehr_cols = ehr_loaded
        out["ehr_procedures"] = _run_real_dataset(
            "Diabetes 130-US EHR (LOS ~ Procedures)", df_ehr, "num_procedures", "time_in_hospital", ehr_cols, cfg
        )
    else:
        print("    (Skipped EHR: run `python data/fetch_ehr_data.py`)", flush=True)

    return out


def main() -> None:
    t0 = time.time()
    print("=" * 76, flush=True)
    print("Running simpson-emm v2 Benchmark Suite (1,000 cohorts/regime + 6 Real Datasets)", flush=True)
    print("=" * 76, flush=True)

    print("\n[Part A] Synthetic Diagnostic Suite...", flush=True)
    syn = run_synthetic_suite()

    print("\n[Part B] Uniform Real-World Diagnostic Suite (B=999, depth<=2)...", flush=True)
    real = run_real_suite()

    summary = {"synthetic": syn, "real_world": real, "elapsed_sec": round(time.time() - t0, 2)}
    out_path = OUT_DIR / "paper1_simpson_diagnostic.json"
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved {out_path} in {summary['elapsed_sec']}s.", flush=True)


if __name__ == "__main__":
    main()
