"""Unit and mathematical property tests for Paper 1: Simpson-Diagnostic EMM."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

from simpson_emm.candidates import build_candidate_pool
from simpson_emm.simpson_emm import (
    analyze_conventional_emm_signatures,
    calibrate_simpson_emm,
    compute_simpson_scores_vectorized,
    diagnose_simpson_emm,
    score_simpson_emm,
    single_column_simpson_scan,
)


def test_proposition1_exact_pooled_slope_decomposition():
    """Verify beta_D = w_S * beta_S + w_comp * beta_comp + w_between * beta_between to 1e-12."""
    rng = np.random.default_rng(123)
    n = 300
    g = rng.integers(0, 3, size=n)
    x = np.array([2.0, 5.0, 8.0])[g] + rng.normal(0.0, 0.7, size=n)
    y = np.array([10.0, 6.0, 2.0])[g] + 0.9 * x + rng.normal(0.0, 0.8, size=n)
    df = pd.DataFrame({"g": g, "a": rng.binomial(1, 0.4, n), "z": rng.normal(size=n)})
    pool = build_candidate_pool(df, ["g", "a", "z"], max_depth=2, min_support=0.10)

    res = compute_simpson_scores_vectorized(pool.masks, x, y, use_hc3=False)
    v = res["valid"]
    w_sum = res["w_sub"][v] + res["w_comp"][v] + res["w_between"][v]
    np.testing.assert_allclose(w_sum, 1.0, atol=1e-12)

    recon = (
        res["w_sub"][v] * res["beta_sub"][v]
        + res["w_comp"][v] * res["beta_comp"][v]
        + res["w_between"][v] * res["beta_between"][v]
    )
    np.testing.assert_allclose(recon, float(res["beta_d"]), atol=1e-12)


def test_corollary_zero_under_pure_effect_modification():
    """When mean(X|S) == mean(X|not S), Q_Rev == 0 and Q_Shift == 0 identically despite huge slope diff."""
    n_half = 100
    x_part = np.linspace(-2.0, 2.0, n_half)
    x = np.concatenate([x_part, x_part])
    s = np.concatenate([np.ones(n_half), np.zeros(n_half)])
    # Huge slope heterogeneity: beta_S = +3.0, beta_{not S} = +0.2, identical mean(X) = 0!
    y = np.concatenate([3.0 * x_part, 0.2 * x_part]) + np.tile([0.1, -0.1], n_half)

    res = compute_simpson_scores_vectorized(s[None, :], x, y, use_hc3=True)
    assert res["q_rev"][0] == 0.0
    assert res["q_shift"][0] == 0.0
    assert res["q_conv_sqrt"][0] > 0.30  # Conventional EMM fires strongly!


def test_scale_invariance_and_complement_symmetry():
    """Verify Q_Rev and Q_Shift are strictly invariant to rescaling X, Y and symmetric in (S, 1-S)."""
    rng = np.random.default_rng(7)
    n = 240
    g = np.repeat([0, 1], 120)
    x = np.array([2.0, 6.0])[g] + rng.normal(0.0, 0.7, n)
    y = np.array([10.0, 2.0])[g] + 1.0 * x + rng.normal(0.0, 0.7, n)
    s = (g == 0).astype(float)
    masks = np.vstack([s, 1.0 - s])

    r1 = compute_simpson_scores_vectorized(masks, x, y, use_hc3=True)
    r2 = compute_simpson_scores_vectorized(masks, 7.3 * x + 11.0, 0.1 * y - 5.0, use_hc3=True)

    # Exact scale invariance
    np.testing.assert_allclose(r1["q_rev"], r2["q_rev"], rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(r1["q_shift"], r2["q_shift"], rtol=1e-11, atol=1e-12)
    # Exact complement symmetry
    np.testing.assert_allclose(r1["q_rev"][0], r1["q_rev"][1], rtol=1e-12)
    np.testing.assert_allclose(r1["q_shift"][0], r1["q_shift"][1], rtol=1e-12)
    assert r1["q_rev"][0] > 4.0


def test_penguins_visible_and_hidden_species_diagnostic():
    """Verify EMM Simpson diagnostic triggers on Palmer Penguins both with and without `species`."""
    pg_path = Path(__file__).resolve().parent.parent / "data" / "penguins.csv"
    if not pg_path.exists():
        return
    pg = pd.read_csv(pg_path).dropna().reset_index(drop=True)
    x = pg["bill_length_mm"].to_numpy(float)
    y = pg["bill_depth_mm"].to_numpy(float)

    # With species visible
    pool_vis = build_candidate_pool(pg, ["species", "island", "sex", "flipper_length_mm", "body_mass_g"], max_depth=1, min_support=0.10)
    top_vis = score_simpson_emm(x, y, pool_vis, rank_by="q_rev")
    assert top_vis[0].is_two_sided_reversal and top_vis[0].q_rev > 4.0
    assert top_vis[0].rule.columns == ("species",)

    # With species HIDDEN -> depth-2 EMM reconstructs Gentoo via Biscoe ∧ flipper_length>197!
    pool_hid = build_candidate_pool(pg, ["island", "sex", "flipper_length_mm", "body_mass_g"], max_depth=2, min_support=0.10)
    top_hid = score_simpson_emm(x, y, pool_hid, rank_by="q_rev")
    cal_hid = calibrate_simpson_emm(x, y, pool_hid, metric="q_rev", n_permutations=99, seed=42)
    assert top_hid[0].is_two_sided_reversal and top_hid[0].q_rev > 2.0 and top_hid[0].q_shift > 3.5
    assert cal_hid.p_value <= 0.01
    assert cal_hid.p_resid <= 0.01 and cal_hid.p_exp <= 0.01


def test_iut_calibration_composite_null_branches():
    """Verify IUT calibration controls BOTH composite-null branches:
    (a) pure intercept shift (Delta=4, balanced X) -> residual-only fires, IUT stays calm;
    (b) pure exposure shift (mu_x shift=3, Delta=0) -> exposure-only fires, IUT stays calm;
    (c) true amalgamation paradox (Delta=-4, mu_x shift=2.5) -> IUT detects at p <= 0.02.
    """
    n = 400
    # (a) Pure intercept shift (balanced X): over 15 draws, IUT FPR must stay low while resid-only spikes
    iut_hits_int = 0
    res_hits_int = 0
    for i in range(15):
        rng = np.random.default_rng(700 + i)
        g = rng.integers(0, 2, size=n)
        x = rng.normal(0.0, 1.0, size=n)
        y = 1.0 + 4.0 * g + 0.8 * x + rng.normal(0.0, 1.0, size=n)
        df = pd.DataFrame({"g": g.astype(str), "a": rng.normal(size=n), "b": rng.normal(size=n)})
        pool = build_candidate_pool(df, ["g", "a", "b"], max_depth=2, min_support=0.10)
        cal = calibrate_simpson_emm(x, y, pool, metric="q_shift", n_permutations=49, seed=10 + i)
        res_hits_int += int(cal.p_resid <= 0.05)
        iut_hits_int += int(cal.p_value <= 0.05)
    assert res_hits_int >= 12  # residual-only strongly over-fires
    assert iut_hits_int <= 3   # IUT controls false alarms cleanly

    # (b) Mirror branch: pure exposure shift (Delta=0, huge X shift): exposure-only can fire, IUT stays calm
    iut_hits_exp = 0
    for i in range(15):
        rng = np.random.default_rng(800 + i)
        g = rng.integers(0, 2, size=n)
        x = 3.0 * g + rng.normal(0.0, 1.0, size=n)
        y = 1.0 + 0.8 * x + rng.normal(0.0, 1.0, size=n)
        df = pd.DataFrame({"g": g.astype(str), "a": rng.normal(size=n), "b": rng.normal(size=n)})
        pool = build_candidate_pool(df, ["g", "a", "b"], max_depth=2, min_support=0.10)
        cal = calibrate_simpson_emm(x, y, pool, metric="q_shift", n_permutations=49, seed=20 + i)
        iut_hits_exp += int(cal.p_value <= 0.05)
    assert iut_hits_exp <= 3

    # (c) Genuine amalgamation paradox (both X shift and intercept shift) -> IUT alerts strongly
    rng = np.random.default_rng(900)
    g = rng.integers(0, 2, size=n)
    x = 2.5 * g + rng.normal(0.0, 0.8, size=n)
    y = -4.0 * g + 0.9 * x + rng.normal(0.0, 0.8, size=n)
    df = pd.DataFrame({"g": g.astype(str), "a": rng.normal(size=n), "b": rng.normal(size=n)})
    pool = build_candidate_pool(df, ["g", "a", "b"], max_depth=2, min_support=0.10)
    cal = calibrate_simpson_emm(x, y, pool, metric="q_shift", n_permutations=99, seed=30)
    assert cal.p_value <= 0.02 and cal.p_resid <= 0.02 and cal.p_exp <= 0.02


def test_depth3_conjunction_recovery():
    """Verify arbitrary max_depth >= 3 cleanly discovers a 3-feature conjunction (a1 ∧ a2 ∧ a3)."""
    rng = np.random.default_rng(1234)
    n = 500
    a1 = rng.binomial(1, 0.72, size=n)
    a2 = rng.binomial(1, 0.72, size=n)
    a3 = rng.binomial(1, 0.72, size=n)
    z3 = (a1 == 1) & (a2 == 1) & (a3 == 1)  # ~37% support
    x = np.where(z3, 2.4, -2.4) + rng.normal(0.0, 0.8, size=n)
    y = np.where(z3, -4.8, 4.8) + 0.95 * x + rng.normal(0.0, 0.8, size=n)
    df = pd.DataFrame({
        "x": x, "y": y,
        "a1": a1, "a2": a2, "a3": a3,
        "noise1": rng.binomial(1, 0.5, size=n),
        "noise2": rng.normal(size=n),
    })

    res_d2 = diagnose_simpson_emm(df, "x", "y", max_depth=2, n_permutations=49, seed=42)
    res_d3 = diagnose_simpson_emm(df, "x", "y", max_depth=3, n_permutations=49, seed=42)

    assert res_d3["status"] == "SIMPSON_REVERSAL_ALERT"
    assert res_d3["cal_q_rev"].p_value <= 0.05
    assert res_d3["cal_q_shift"].p_value <= 0.05
    assert set(res_d3["top_q_rev"][0].rule.columns) == {"a1", "a2", "a3"}
    assert set(res_d3["top_q_shift"][0].rule.columns) == {"a1", "a2", "a3"}
    assert len(res_d3["top_q_rev"][0].rule.predicates) == 3
    # Depth-3 strictly beats depth-2 on the planted 3-feature conjunction
    assert res_d3["top_q_rev"][0].q_rev > res_d2["top_q_rev"][0].q_rev + 2.0
