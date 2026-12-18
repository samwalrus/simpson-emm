"""Comprehensive benchmark suite for Paper 1:
'When the Whole Disagrees with Its Parts: Exceptional Model Mining as a Diagnostic for Simpson's and Amalgamation Paradoxes'

Runs:
  Part A — Synthetic Diagnostic Suite (50–100 cohorts per regime, B=99 permutations, exact Clopper-Pearson CIs):
    S1. Pure Linear Null (beta_0 = +0.8, no confounding) -> False-alarm control
    S2. Weak-Slope Linear Null (beta_0 = +0.05, noise-flip stress test) -> False-alarm control
    S2b/S2c. Composite-Null Pure Intercept Shift (Delta in {2.0, 4.0}, balanced X, identical slopes) -> Residual-only vs IUT!
    S2d. Composite-Null Pure Exposure Shift (mu_x shift = 3.0, Delta = 0, identical slopes) -> Exposure-only vs IUT!
    S3. Ordinary Effect Modification (beta_S = +1.8, beta_{not S} = +0.2, balanced X) -> Separates EMM slope-het from amalgamation!
    S4. Confounding Strength Sweep (rho in {0.5, 1.0, 1.5, 2.0}, visible 3-group) -> Sensitivity & ranking
    S5. Hidden Grouping Variable (true group deleted; noisy proxies only) -> Sensitivity via proxies
    S6. Composite Conjunctive Confounder (a1 AND a2; no single column flips both sides!) -> Depth-2 EMM vs 1-column scan!
    S7. Search-Space Complexity Sweep (p_noise in {4, 10, 20, 32}, depth-2 up to ~7,850 partitions) -> IUT FPR scaling
    S8. Post-Outcome Collider Trap (X -> Z_col <- Y Berkson reversal) -> Shows why EMM flags aggregation anomalies for causal audit!

  Part B — Real-World Diagnostic Suite (B=499 permutations, IUT calibration, 6 datasets):
    1. Palmer Penguins (visible species AND hidden species -> depth-2 Biscoe ∧ flipper>197! + Post-mixed-model second-order sex check)
    2. Fisher's Iris (sepal_width ~ sepal_length, visible AND hidden species)
    3. UCI Diabetes 130-US Hospitals EHR (LOS ~ Procedures, 8,000 encounters, 18 specialties)
    4. Adult Income (high_income ~ educ_num, 3,999 records)
    5. Pima Diabetes (diabetes ~ glucose, 724 records)
    6. Statlog Heart (heart_disease ~ max_hr, 270 records)
"""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
from scipy.stats import beta as beta_dist
from sklearn.datasets import load_iris

from simpson_emm.candidates import build_candidate_pool
from simpson_emm.mixed_nuisance import cross_fit_double_residualize
from simpson_emm.simpson_emm import (
    analyze_conventional_emm_signatures,
    calibrate_simpson_emm,
    compute_simpson_scores_vectorized,
    deduplicate_complement_partitions,
    score_simpson_emm,
    single_column_simpson_scan,
)


def _load_diabetes_ehr_cohort(max_n: int = 8000, seed: int = 42):
    """Load deduplicated first-encounter Diabetes 130-US Hospitals EHR cohort."""
    csv_path = DATA_DIR / "diabetes_130_us_hospitals.csv"
    if not csv_path.exists():
        return None, None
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
    adm_cols = [
        "age_num", "race", "gender", "emergency_admit", "prior_inpatient", "high_diag_burden",
        "a1c_tested", "a1c_high", "glu_tested", "insulin_changed", "insulin_any",
        "med_changed", "on_metformin", "on_diabetes_med",
    ]
    return df, adm_cols

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
OUT_DIR = ROOT_DIR / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def cp_ci(k: int, n: int, alpha: float = 0.05) -> List[float]:
    lo = 0.0 if k == 0 else float(beta_dist.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k == n else float(beta_dist.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return [round(100.0 * lo, 1), round(100.0 * hi, 1)]


def _eval_regime(
    name: str,
    gen_fn,
    n_cohorts: int = 50,
    n_perms: int = 99,
    max_depth: int = 2,
    min_support: float = 0.10,
    seed_offset: int = 0,
) -> Dict:
    alerts = {
        "conv_emm_p05": 0,
        "conv_top5_has_1sided_flip": 0,
        "conv_top5_has_2sided_rev": 0,
        "conv_top5_has_2sided_shift": 0,
        "single_col_z2": 0,
        "q_rev_d1_p05": 0,
        "q_rev_d2_p05": 0,
        "q_shift_d2_p05": 0,
        "q_shift_d2_resid_p05": 0,
        "q_shift_d2_exp_p05": 0,
        "q_rev_d2_uncal_z2": 0,
    }
    target_rank1 = {"conv_emm": 0, "q_rev_d1": 0, "q_rev_d2": 0, "q_shift_d2": 0}
    mean_top5_revs = []
    mean_top5_flips = []
    mean_top5_shifts = []
    mean_n_parts = []
    mean_beta_d = []

    for i in range(n_cohorts):
        seed = seed_offset + i
        df, x, y, cols, target_cols = gen_fn(seed)
        xc, yc = x - x.mean(), y - y.mean()
        mean_beta_d.append(float((xc @ yc) / max(float(xc @ xc), 1e-12)))

        pool1 = build_candidate_pool(df, cols, max_depth=1, min_support=min_support)
        pool2 = build_candidate_pool(df, cols, max_depth=max_depth, min_support=min_support)

        # RQ1: Conventional EMM signatures
        sig = analyze_conventional_emm_signatures(x, y, pool2, top_k=5)
        mean_top5_revs.append(sig["n_two_sided_reversals"])
        mean_top5_flips.append(sig["n_one_sided_flips"])
        mean_top5_shifts.append(sig["n_two_sided_shifts"])
        alerts["conv_top5_has_1sided_flip"] += int(sig["n_one_sided_flips"] >= 1)
        alerts["conv_top5_has_2sided_rev"] += int(sig["n_two_sided_reversals"] >= 1)
        alerts["conv_top5_has_2sided_shift"] += int(sig["n_two_sided_shifts"] >= 1)
        if target_cols and sig["top_rules"] and set(sig["top_rules"][0]["columns"]) == set(target_cols):
            target_rank1["conv_emm"] += 1

        # Single-column scan baseline
        sc = single_column_simpson_scan(df, x, y, cols)
        alerts["single_col_z2"] += int(sc["best_min_z_rev"] >= 2.0)

        # Depth-1 IUT calibration
        c_rev1 = calibrate_simpson_emm(x, y, pool1, metric="q_rev", n_permutations=n_perms, seed=seed + 20000, mode="intersection_union")

        # Fast joint Intersection-Union permutation test for depth-2 (residual + exposure branches)
        _, masks2 = deduplicate_complement_partitions(pool2)
        obs2 = compute_simpson_scores_vectorized(masks2, x, y, use_hc3=False)
        obs_conv, obs_rev2, obs_sh2 = float(np.max(obs2["q_conv_sqrt"])), float(np.max(obs2["q_rev"])), float(np.max(obs2["q_shift"]))
        n_obs = len(x)
        mx, my = float(x.mean()), float(y.mean())
        xc2, yc2 = x - mx, y - my
        bd2 = float((xc2 @ yc2) / max(float(xc2 @ xc2), 1e-12))
        yhat2 = my + bd2 * xc2
        res2 = y - yhat2

        # Branch 1: Residual permutation (fixes X, tests (Y - beta X) _|_ W)
        rng_r = np.random.default_rng(seed + 30000)
        cnt_conv = cnt_rev2_r = cnt_sh2_r = 0
        for _ in range(n_perms):
            yb = yhat2 + res2[rng_r.permutation(n_obs)]
            rb = compute_simpson_scores_vectorized(masks2, x, yb, use_hc3=False)
            cnt_conv += int(float(np.max(rb["q_conv_sqrt"])) >= obs_conv - 1e-12)
            cnt_rev2_r += int(float(np.max(rb["q_rev"])) >= obs_rev2 - 1e-12)
            cnt_sh2_r += int(float(np.max(rb["q_shift"])) >= obs_sh2 - 1e-12)
        p_conv = (1 + cnt_conv) / (n_perms + 1)
        p_rev2_r = (1 + cnt_rev2_r) / (n_perms + 1)
        p_sh2_r = (1 + cnt_sh2_r) / (n_perms + 1)

        # Branch 2: Exposure permutation (fixes r = Y - beta_D X preserving f(W), tests X _|_ W)
        rng_e = np.random.default_rng(seed + 1_030_003)
        cnt_rev2_e = cnt_sh2_e = 0
        for _ in range(n_perms):
            xb = x[rng_e.permutation(n_obs)]
            yb = res2 + my + bd2 * (xb - mx)
            rb = compute_simpson_scores_vectorized(masks2, xb, yb, use_hc3=False)
            cnt_rev2_e += int(float(np.max(rb["q_rev"])) >= obs_rev2 - 1e-12)
            cnt_sh2_e += int(float(np.max(rb["q_shift"])) >= obs_sh2 - 1e-12)
        p_rev2_e = (1 + cnt_rev2_e) / (n_perms + 1)
        p_sh2_e = (1 + cnt_sh2_e) / (n_perms + 1)

        # Berger Intersection-Union Test p-value = max(p_resid, p_exp)
        p_rev2 = max(p_rev2_r, p_rev2_e)
        p_sh2 = max(p_sh2_r, p_sh2_e)

        alerts["conv_emm_p05"] += int(p_conv <= 0.05)
        alerts["q_rev_d1_p05"] += int(c_rev1.p_value <= 0.05)
        alerts["q_rev_d2_p05"] += int(p_rev2 <= 0.05)
        alerts["q_shift_d2_p05"] += int(p_sh2 <= 0.05)
        alerts["q_shift_d2_resid_p05"] += int(p_sh2_r <= 0.05)
        alerts["q_shift_d2_exp_p05"] += int(p_sh2_e <= 0.05)
        alerts["q_rev_d2_uncal_z2"] += int(obs_rev2 >= 2.0)
        mean_n_parts.append(int(masks2.shape[0]))

        if target_cols:
            r1 = score_simpson_emm(x, y, pool1, rank_by="q_rev", use_hc3=False)
            r2 = score_simpson_emm(x, y, pool2, rank_by="q_rev", use_hc3=False)
            s2 = score_simpson_emm(x, y, pool2, rank_by="q_shift", use_hc3=False)
            if r1 and r1[0].q_rev > 0 and set(r1[0].rule.columns) == set(target_cols):
                target_rank1["q_rev_d1"] += 1
            if r2 and r2[0].q_rev > 0 and set(r2[0].rule.columns) == set(target_cols):
                target_rank1["q_rev_d2"] += 1
            if s2 and s2[0].q_shift > 0 and set(s2[0].rule.columns) == set(target_cols):
                target_rank1["q_shift_d2"] += 1

    return {
        "regime": name,
        "n_cohorts": n_cohorts,
        "mean_beta_global": round(float(np.mean(mean_beta_d)), 3),
        "mean_partitions_d2": round(float(np.mean(mean_n_parts)), 1),
        "mean_conv_top5_one_sided_flips": round(float(np.mean(mean_top5_flips)), 2),
        "mean_conv_top5_two_sided_revs": round(float(np.mean(mean_top5_revs)), 2),
        "mean_conv_top5_two_sided_shifts": round(float(np.mean(mean_top5_shifts)), 2),
        "rates_pct": {k: round(100.0 * v / n_cohorts, 1) for k, v in alerts.items()},
        "counts": alerts,
        "ci_95_pct": {k: cp_ci(v, n_cohorts) for k, v in alerts.items()},
        "target_rank1_pct": {k: round(100.0 * v / n_cohorts, 1) for k, v in target_rank1.items()},
    }


# --- Synthetic Generators ---

def _gen_linear_null(seed: int, beta0: float = 0.8, n: int = 360, n_noise: int = 8):
    rng = np.random.default_rng(seed)
    x = rng.normal(0.0, 1.2, n)
    y = 1.0 + beta0 * x + rng.normal(0.0, 1.0, n)
    data = {f"bin_{j}": rng.binomial(1, 0.45, n) for j in range(n_noise // 2)}
    data.update({f"num_{j}": rng.normal(0.0, 1.0, n) for j in range(n_noise - n_noise // 2)})
    df = pd.DataFrame(data)
    return df, x, y, list(df.columns), None


def _gen_pure_intercept_null(seed: int, delta: float = 2.0, n: int = 400):
    """Composite null branch 1: group intercept shift Delta, identical slopes, balanced X (X _|_ G).
    Zero population amalgamation distortion — exposes residual-only permutation inflation."""
    rng = np.random.default_rng(seed)
    g = rng.binomial(1, 0.50, n)
    x = rng.normal(0.0, 1.0, n)  # Independent of g!
    y = 1.0 + delta * g + 0.80 * x + rng.normal(0.0, 1.0, n)
    data = {"grp_int": g, **{f"bin_{j}": rng.binomial(1, 0.45, n) for j in range(4)}, **{f"num_{j}": rng.normal(size=n) for j in range(3)}}
    df = pd.DataFrame(data)
    return df, x, y, list(df.columns), None


def _gen_pure_exposure_null(seed: int, mu_shift: float = 3.0, n: int = 400):
    """Composite null branch 2 (mirror): group exposure shift mu_shift, identical intercepts & slopes.
    Zero population amalgamation distortion — verifies residual branch inside IUT controls FPR."""
    rng = np.random.default_rng(seed)
    g = rng.binomial(1, 0.50, n)
    x = mu_shift * g + rng.normal(0.0, 1.0, n)
    y = 1.0 + 0.80 * x + rng.normal(0.0, 1.0, n)  # No group effect on Y|X!
    data = {"grp_exp": g, **{f"bin_{j}": rng.binomial(1, 0.45, n) for j in range(4)}, **{f"num_{j}": rng.normal(size=n) for j in range(3)}}
    df = pd.DataFrame(data)
    return df, x, y, list(df.columns), None


def _gen_ordinary_effect_mod(seed: int, n: int = 360):
    """Strong slope heterogeneity (beta_S=+1.8, beta_{not S}=+0.2), balanced X -> NO Simpson's Paradox."""
    rng = np.random.default_rng(seed)
    mod = rng.binomial(1, 0.40, n)
    x = rng.normal(0.0, 1.1, n)  # Independent of mod!
    y = 1.0 + (0.2 + 1.6 * mod) * x + rng.normal(0.0, 0.8, n)
    data = {"effect_mod": mod, **{f"bin_{j}": rng.binomial(1, 0.45, n) for j in range(4)}, **{f"num_{j}": rng.normal(size=n) for j in range(3)}}
    df = pd.DataFrame(data)
    return df, x, y, list(df.columns), None


def _gen_simpson_visible(seed: int, rho: float = 1.5, n: int = 360):
    """3-group Simpson's Paradox with visible `site` column + 7 distractors."""
    rng = np.random.default_rng(seed)
    g = np.repeat([0, 1, 2], n // 3)
    mu_x = np.array([-1.6, 0.0, 1.6]) * rho
    alpha_g = np.array([3.2, 0.0, -3.2]) * rho
    x = mu_x[g] + rng.normal(0.0, 0.75, n)
    y = alpha_g[g] + 0.90 * x + rng.normal(0.0, 0.85, n)
    data = {"site": np.array([f"S{k}" for k in g])}
    for j in range(4):
        data[f"bin_{j}"] = rng.binomial(1, 0.45, n)
    for j in range(3):
        data[f"num_{j}"] = rng.normal(size=n)
    df = pd.DataFrame(data)
    return df, x, y, list(df.columns), ["site"]


def _gen_simpson_hidden_proxies(seed: int, n: int = 360):
    """Hidden 2-group Simpson's Paradox: true group DELETED, only noisy proxies (80% fidelity) remain."""
    rng = np.random.default_rng(seed)
    g = np.repeat([0, 1], n // 2)
    mu_x = np.array([-2.2, 2.2])
    alpha_g = np.array([4.5, -4.5])
    x = mu_x[g] + rng.normal(0.0, 0.85, n)
    y = alpha_g[g] + 0.90 * x + rng.normal(0.0, 0.85, n)
    # Noisy binary proxy (~82% match) + noisy continuous proxy
    p_bin = np.where(rng.random(n) < 0.82, g, 1 - g)
    p_num = g + rng.normal(0.0, 0.65, n)
    data = {"proxy_bin": p_bin, "proxy_num": p_num}
    for j in range(4):
        data[f"bin_{j}"] = rng.binomial(1, 0.45, n)
    for j in range(2):
        data[f"num_{j}"] = rng.normal(size=n)
    df = pd.DataFrame(data)
    return df, x, y, list(df.columns), None


def _gen_composite_conjunctive_simpson(seed: int, n: int = 400):
    """Composite hidden confounder Z* = (a1 == 1) AND (a2 == 1).
    Neither a1 alone nor a2 alone isolates Z* cleanly -> single-column scan misses it,
    while depth-2 EMM conjunction `a1=1 ∧ a2=1` cleanly reverses both sides!"""
    rng = np.random.default_rng(seed)
    # Make a1 and a2 independent binary (p=0.65 each -> P(a1=1 & a2=1) = 0.4225)
    a1 = rng.binomial(1, 0.65, n)
    a2 = rng.binomial(1, 0.65, n)
    z_star = (a1 == 1) & (a2 == 1)
    # Strong Simpson shift ONLY on the conjunction z_star!
    x = np.where(z_star, 2.5, -2.5) + rng.normal(0.0, 0.85, n)
    y = np.where(z_star, -5.0, 5.0) + 0.95 * x + rng.normal(0.0, 0.85, n)
    data = {"a1": a1, "a2": a2}
    for j in range(4):
        data[f"bin_{j}"] = rng.binomial(1, 0.45, n)
    for j in range(2):
        data[f"num_{j}"] = rng.normal(size=n)
    df = pd.DataFrame(data)
    return df, x, y, list(df.columns), ["a1", "a2"]


def _gen_collider_trap(seed: int, n: int = 400):
    """Berkson post-outcome collider: X -> Z_col <- Y with positive true slope +0.5.
    Conditioning on Z_col flips BOTH sides negative, proving EMM flags aggregation
    anomalies that require causal verification before adjustment!"""
    rng = np.random.default_rng(seed)
    x = rng.normal(0.0, 1.0, n)
    y = 0.50 * x + rng.normal(0.0, 0.80, n)
    z_col = (1.6 * x + 1.6 * y + rng.normal(0.0, 0.35, n) > 0.0).astype(int)
    data = {"collider_z": z_col}
    for j in range(4):
        data[f"bin_{j}"] = rng.binomial(1, 0.45, n)
    for j in range(2):
        data[f"num_{j}"] = rng.normal(size=n)
    df = pd.DataFrame(data)
    return df, x, y, list(df.columns), ["collider_z"]


def run_synthetic_suite() -> Dict:
    regimes = [
        ("S1_linear_null_b08", lambda s: _gen_linear_null(s, beta0=0.8), 100, 50),
        ("S2_weak_slope_null_b005", lambda s: _gen_linear_null(s, beta0=0.05), 200, 50),
        ("S2b_intercept_null_d2", lambda s: _gen_pure_intercept_null(s, delta=2.0), 230, 100),
        ("S2c_intercept_null_d4", lambda s: _gen_pure_intercept_null(s, delta=4.0), 340, 100),
        ("S2d_exposure_null_m3", lambda s: _gen_pure_exposure_null(s, mu_shift=3.0), 450, 100),
        ("S3_ordinary_effect_mod", _gen_ordinary_effect_mod, 600, 50),
        ("S4a_simpson_weak_rho05", lambda s: _gen_simpson_visible(s, rho=0.5), 700, 50),
        ("S4b_simpson_mod_rho10", lambda s: _gen_simpson_visible(s, rho=1.0), 800, 50),
        ("S4c_simpson_strong_rho15", lambda s: _gen_simpson_visible(s, rho=1.5), 900, 50),
        ("S4d_simpson_vstrong_rho20", lambda s: _gen_simpson_visible(s, rho=2.0), 1000, 50),
        ("S5_hidden_group_proxies", _gen_simpson_hidden_proxies, 1100, 50),
        ("S6_composite_conjunction", _gen_composite_conjunctive_simpson, 1200, 50),
        ("S8_collider_trap", _gen_collider_trap, 1300, 50),
    ]
    results = {}
    for name, fn, off, n_coh in regimes:
        print(f"  Running {name} (n={n_coh})...", flush=True)
        results[name] = _eval_regime(name, fn, n_cohorts=n_coh, n_perms=99, seed_offset=off)

    # S7: Search-space complexity sweep under weak-slope linear null (p_noise in 4, 10, 20, 32 -> ~40 to ~4,000+ depth-2 partitions)
    print("  Running S7 search-space complexity sweep...", flush=True)
    sweep = {}
    for p_noise in [4, 10, 20, 32]:
        print(f"    S7 p_noise={p_noise}...", flush=True)
        sweep[f"p_{p_noise}"] = _eval_regime(
            f"S7_null_p{p_noise}",
            lambda s, pn=p_noise: _gen_linear_null(s, beta0=0.05, n=360, n_noise=pn),
            n_cohorts=50,
            n_perms=99,
            seed_offset=2000 + 100 * p_noise,
        )
    results["S7_search_space_sweep"] = sweep
    return results


def _run_real_dataset(
    name: str,
    df: pd.DataFrame,
    x: np.ndarray,
    y: np.ndarray,
    feature_cols: List[str],
    max_depth: int = 2,
    min_support: float = 0.08,
    n_perms: int = 499,
) -> Dict:
    pool1 = build_candidate_pool(df, feature_cols, max_depth=1, min_support=min_support)
    pool2 = build_candidate_pool(df, feature_cols, max_depth=max_depth, min_support=min_support)

    conv_sig = analyze_conventional_emm_signatures(x, y, pool1, top_k=5)
    top_rev1 = score_simpson_emm(x, y, pool1, rank_by="q_rev", use_hc3=True)
    top_rev2 = score_simpson_emm(x, y, pool2, rank_by="q_rev", use_hc3=True)
    top_sh2 = score_simpson_emm(x, y, pool2, rank_by="q_shift", use_hc3=True)
    sc = single_column_simpson_scan(df, x, y, feature_cols)

    cal_rev1 = calibrate_simpson_emm(x, y, pool1, metric="q_rev", n_permutations=n_perms, seed=42, mode="intersection_union")
    cal_rev2 = calibrate_simpson_emm(x, y, pool2, metric="q_rev", n_permutations=n_perms, seed=42, mode="intersection_union")
    cal_sh2 = calibrate_simpson_emm(x, y, pool2, metric="q_shift", n_permutations=n_perms, seed=42, mode="intersection_union")

    def _fmt_top(recs, k=5):
        return [
            {
                "rule": r.rule.rule_id,
                "support": round(r.support, 3),
                "beta_sub": round(r.beta_sub, 4),
                "beta_comp": round(r.beta_comp, 4),
                "beta_within": round(r.beta_within, 4),
                "abs_slope_shift": round(abs(r.beta_within - r.beta_global), 4),
                "w_between": round(r.w_between, 3),
                "is_rev": r.is_two_sided_reversal,
                "is_shift": r.is_two_sided_shift,
                "q_rev_hc3": round(r.q_rev, 3),
                "q_shift_hc3": round(r.q_shift, 3),
            }
            for r in recs[:k]
        ]

    return {
        "dataset": name,
        "n": int(len(df)),
        "beta_global": conv_sig["beta_global"],
        "n_partitions_d1": cal_rev1.n_partitions_tested,
        "n_partitions_d2": cal_rev2.n_partitions_tested,
        "conv_emm_d1_top5": conv_sig,
        "single_col_scan_top": sc["best_column"],
        "single_col_scan_min_z": sc["best_min_z_rev"],
        "q_rev_d1_top5": _fmt_top(top_rev1, 5),
        "q_rev_d2_top5": _fmt_top(top_rev2, 5),
        "q_shift_d2_top5": _fmt_top(top_sh2, 5),
        "cal_q_rev_d1": {"max_ols": round(cal_rev1.observed_max, 3), "p": round(cal_rev1.p_value, 4), "p_resid": round(cal_rev1.p_resid, 4), "p_exp": round(cal_rev1.p_exp, 4), "null_q95": round(cal_rev1.null_q95, 3)},
        "cal_q_rev_d2": {"max_ols": round(cal_rev2.observed_max, 3), "p": round(cal_rev2.p_value, 4), "p_resid": round(cal_rev2.p_resid, 4), "p_exp": round(cal_rev2.p_exp, 4), "null_q95": round(cal_rev2.null_q95, 3)},
        "cal_q_shift_d2": {"max_ols": round(cal_sh2.observed_max, 3), "p": round(cal_sh2.p_value, 4), "p_resid": round(cal_sh2.p_resid, 4), "p_exp": round(cal_sh2.p_exp, 4), "null_q95": round(cal_sh2.null_q95, 3)},
    }


def run_real_suite(n_perms: int = 499) -> Dict:
    out = {}

    # 1. Palmer Penguins (visible AND hidden species + post-mixed-model check!)
    print("  [Real 1/6] Palmer Penguins (visible, hidden species, and post-mixed-model)...", flush=True)
    pg = pd.read_csv(DATA_DIR / "penguins.csv").dropna().reset_index(drop=True)
    x_pg = pg["bill_length_mm"].to_numpy(float)
    y_pg = pg["bill_depth_mm"].to_numpy(float)
    out["penguins_visible"] = _run_real_dataset(
        "Palmer Penguins (species visible)", pg, x_pg, y_pg,
        ["species", "island", "sex", "flipper_length_mm", "body_mass_g"], max_depth=2, min_support=0.10, n_perms=n_perms
    )
    out["penguins_hidden_species"] = _run_real_dataset(
        "Palmer Penguins (species HIDDEN)", pg, x_pg, y_pg,
        ["island", "sex", "flipper_length_mm", "body_mass_g"], max_depth=2, min_support=0.10, n_perms=n_perms
    )
    # Post-mixed-model second-order check (after conditioning on species -> Q_Shift flags `sex`!)
    fit_sp = cross_fit_double_residualize(x_pg, y_pg, groups=pg["species"].to_numpy(), random_state=42)
    out["penguins_post_species_reml"] = _run_real_dataset(
        "Palmer Penguins (after REML species adjustment)", pg, fit_sp.x_tilde, fit_sp.y_tilde,
        ["island", "sex", "flipper_length_mm", "body_mass_g"], max_depth=1, min_support=0.10, n_perms=n_perms
    )

    # 2. Fisher's Iris (sepal_width ~ sepal_length, visible AND hidden species!)
    print("  [Real 2/6] Fisher's Iris (visible & hidden species)...", flush=True)
    iris_bunch = load_iris(as_frame=True)
    ir = iris_bunch.frame.copy()
    ir["species"] = ir["target"].map(dict(enumerate(iris_bunch.target_names)))
    ir = ir.rename(columns={
        "sepal length (cm)": "sepal_length",
        "sepal width (cm)": "sepal_width",
        "petal length (cm)": "petal_length",
        "petal width (cm)": "petal_width",
    })
    x_ir = ir["sepal_length"].to_numpy(float)
    y_ir = ir["sepal_width"].to_numpy(float)
    out["iris_visible"] = _run_real_dataset(
        "Iris (species visible)", ir, x_ir, y_ir,
        ["species", "petal_length", "petal_width"], max_depth=2, min_support=0.12, n_perms=n_perms
    )
    out["iris_hidden_species"] = _run_real_dataset(
        "Iris (species HIDDEN)", ir, x_ir, y_ir,
        ["petal_length", "petal_width"], max_depth=2, min_support=0.12, n_perms=n_perms
    )

    # 3. UCI Diabetes 130-US Hospitals EHR (LOS ~ Procedures, 8,000 encounters, admissible cols)
    print("  [Real 3/6] UCI Diabetes 130-US EHR (LOS ~ Procedures)...", flush=True)
    df_ehr, adm_cols = _load_diabetes_ehr_cohort(max_n=8000, seed=42)
    if df_ehr is not None:
        out["ehr_procedures"] = _run_real_dataset(
            "Diabetes 130-US EHR (LOS ~ Procedures)", df_ehr,
            df_ehr["num_procedures"].to_numpy(float), df_ehr["time_in_hospital"].to_numpy(float),
            adm_cols, max_depth=1, min_support=0.05, n_perms=n_perms
        )
    else:
        print("    (Skipped EHR: run `python data/fetch_ehr_data.py` to download diabetes_130_us_hospitals.csv)", flush=True)

    # 4. Adult Income (high_income ~ educ_num)
    print("  [Real 4/6] Adult Income (high_income ~ educ_num)...", flush=True)
    adult_path = DATA_DIR / "adult_income.csv"
    if adult_path.exists():
        ad = pd.read_csv(adult_path).replace("?", np.nan).dropna().reset_index(drop=True)
        ad["y_high"] = (ad["class"].str.strip().isin([">50K", ">50K."])).astype(float)
        ad = pd.concat([g.sample(int(4000 * len(g) / len(ad)), random_state=42) for _, g in ad.groupby("class")], ignore_index=True)
        out["adult_income"] = _run_real_dataset(
            "Adult Income (high_income ~ educ_num)", ad,
            ad["education-num"].to_numpy(float), ad["y_high"].to_numpy(float),
            ["age", "sex", "race", "marital-status", "workclass", "hours-per-week", "occupation"],
            max_depth=1, min_support=0.08, n_perms=n_perms
        )
    else:
        print("    (Skipped Adult Income: run `python data/fetch_real_data.py` to download adult_income.csv)", flush=True)

    # 5. Pima Diabetes (diabetes ~ glucose — negative control)
    print("  [Real 5/6] Pima Diabetes (diabetes ~ glucose)...", flush=True)
    pi = pd.read_csv(DATA_DIR / "pima_diabetes.csv")
    pi = pi[(pi["plas"] > 0) & (pi["mass"] > 0) & (pi["pres"] > 0)].reset_index(drop=True)
    pi["y"] = (pi["class"] == "tested_positive").astype(float)
    out["pima_diabetes"] = _run_real_dataset(
        "Pima Diabetes (diabetes ~ glucose)", pi,
        pi["plas"].to_numpy(float), pi["y"].to_numpy(float),
        ["age", "pedi", "preg", "mass", "pres", "skin", "insu"],
        max_depth=2, min_support=0.10, n_perms=n_perms
    )

    # 6. Statlog Heart (heart_disease ~ max_hr)
    print("  [Real 6/6] Statlog Heart...", flush=True)
    ht = pd.read_csv(DATA_DIR / "statlog_heart.csv")
    # Identify target and numeric columns cleanly
    ht_cols = list(ht.columns)
    y_col = ht_cols[-1]
    y_ht = (ht[y_col].astype(str).isin(["present", "2", "1"]) if not pd.api.types.is_numeric_dtype(ht[y_col]) else (ht[y_col].to_numpy(float) > ht[y_col].median())).astype(float)
    x_col = "maximum_heart_rate_achieved" if "maximum_heart_rate_achieved" in ht.columns else ht_cols[7]
    feat_ht = [c for c in ht_cols if c not in (x_col, y_col)]
    out["statlog_heart"] = _run_real_dataset(
        f"Statlog Heart ({y_col} ~ {x_col})", ht,
        ht[x_col].to_numpy(float), y_ht, feat_ht,
        max_depth=2, min_support=0.12, n_perms=n_perms
    )
    return out


def main() -> None:
    t0 = time.time()
    print("=" * 72, flush=True)
    print("Running Paper 1: EMM as a Diagnostic for Simpson's Paradox", flush=True)
    print("=" * 72, flush=True)

    print("\n[Part A] Synthetic Diagnostic Suite...", flush=True)
    syn = run_synthetic_suite()

    print("\n[Part B] Real-World Diagnostic Suite (B=499)...", flush=True)
    real = run_real_suite(n_perms=499)

    summary = {"synthetic": syn, "real_world": real, "elapsed_sec": round(time.time() - t0, 2)}
    out_path = OUT_DIR / "paper1_simpson_diagnostic.json"
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved {out_path} in {summary['elapsed_sec']}s.", flush=True)


if __name__ == "__main__":
    main()
