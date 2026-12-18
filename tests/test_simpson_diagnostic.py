"""Comprehensive unit, property, CLI, and stress-regression tests for simpson-emm v2."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.datasets import load_iris

from simpson_emm import (
    DiagnosticConfig,
    build_partition_pool,
    cross_fit_double_residualize,
    diagnose_simpson_emm,
    evaluate_cooks_emm,
    evaluate_leman_emm,
    evaluate_partition_pool,
    evaluate_stratified_column_scan,
    rank_records,
)
from simpson_emm.cli import main as cli_main
from simpson_emm.simpson_emm import _ols_hc3


def test_robinson_exact_kway_decomposition():
    """Verify (1 - w_B)*beta_within + w_B*beta_between == beta_D to 1e-12 for binary, K-way, and cross-classified pools."""
    rng = np.random.default_rng(123)
    n = 360
    g = rng.integers(0, 4, size=n)
    x = np.array([-2.0, -0.5, 1.0, 2.5])[g] + rng.normal(0.0, 0.7, size=n)
    y = np.array([8.0, 4.0, 0.0, -4.0])[g] + 0.9 * x + rng.normal(0.0, 0.8, size=n)
    df = pd.DataFrame({"site": [f"S{k}" for k in g], "a": rng.binomial(1, 0.45, n), "z": rng.normal(size=n)})
    pool = build_partition_pool(df, ["site", "a", "z"], max_depth=2, min_support=0.10)
    recs, _ = evaluate_partition_pool(x, y, pool, n_bootstrap=49, seed=7)
    assert len(recs) > 5
    for r in recs:
        recon = (1.0 - r.w_between) * r.beta_within + r.w_between * r.beta_between
        np.testing.assert_allclose(recon, r.beta_global, atol=1e-12)


def test_corollary_zero_under_pure_effect_modification():
    """When E[X|S] == E[X|not S], Q_Shift == Q_Rev == 0 identically, while Leman (2008) & Cook's (2012) fire."""
    n_half = 120
    x_part = np.linspace(-2.0, 2.0, n_half)
    x = np.concatenate([x_part, x_part])
    s = np.concatenate([np.ones(n_half, dtype=int), np.zeros(n_half, dtype=int)])
    y = np.concatenate([2.5 * x_part, 0.2 * x_part]) + np.tile([0.15, -0.15], n_half)
    df = pd.DataFrame({"mod": s})
    pool = build_partition_pool(df, ["mod"], max_depth=1, min_support=0.10)
    recs, cal = evaluate_partition_pool(x, y, pool, n_bootstrap=99, seed=42)
    assert recs[0].q_shift == 0.0
    assert recs[0].q_rev == 0.0
    assert cal.p_amalg == 1.0
    lem = evaluate_leman_emm(x, y, pool, n_bootstrap=99, seed=42)
    ck = evaluate_cooks_emm(x, y, pool, n_permutations=49, seed=42)
    assert lem["p_value"] <= 0.05
    assert ck["p_value"] <= 0.05


def test_scale_invariance_and_hc3_accuracy():
    """Verify Q_Shift and Q_Rev are strictly scale-invariant and HC3 matches exact leverage-adjusted formula."""
    rng = np.random.default_rng(7)
    n = 240
    g = np.repeat([0, 1], 120)
    x = np.array([2.0, 6.0])[g] + rng.normal(0.0, 0.7, n)
    # Heteroscedastic errors
    y = np.array([10.0, 2.0])[g] + 1.0 * x + rng.normal(0.0, 0.3 + 0.15 * np.abs(x), n)
    df = pd.DataFrame({"g": g})
    pool = build_partition_pool(df, ["g"], max_depth=1, min_support=0.10)

    r1, _ = evaluate_partition_pool(x, y, pool, n_bootstrap=49, seed=1)
    r2, _ = evaluate_partition_pool(7.3 * x + 11.0, 0.15 * y - 5.0, pool, n_bootstrap=49, seed=1)
    np.testing.assert_allclose(r1[0].q_shift, r2[0].q_shift, rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(r1[0].q_rev, r2[0].q_rev, rtol=1e-11, atol=1e-12)

    # Verify _ols_hc3 directly against matrix formula (X'X)^-1 X' diag(e^2 / (1-h)^2) X (X'X)^-1
    X = np.column_stack([np.ones(n), x])
    beta_hat = np.linalg.lstsq(X, y, rcond=None)[0]
    e = y - X @ beta_hat
    XtX_inv = np.linalg.inv(X.T @ X)
    h = np.sum((X @ XtX_inv) * X, axis=1)
    omega = (e / (1.0 - h)) ** 2
    cov_hc3 = XtX_inv @ (X.T * omega) @ X @ XtX_inv
    b_fn, se_fn = _ols_hc3(x, y)
    np.testing.assert_allclose(b_fn, beta_hat[1], atol=1e-12)
    np.testing.assert_allclose(se_fn, np.sqrt(cov_hc3[1, 1]), atol=1e-12)


def test_deterministic_tie_breaking_and_equivalent_rules_on_iris():
    """Iris species=setosa and petal_width<=0.67 define the exact same partition; verify deterministic naming & grouping."""
    iris_b = load_iris(as_frame=True)
    ir = iris_b.frame.copy()
    ir["species"] = ir["target"].map(dict(enumerate(iris_b.target_names)))
    ir = ir.rename(columns={
        "sepal length (cm)": "sepal_length",
        "sepal width (cm)": "sepal_width",
        "petal length (cm)": "petal_length",
        "petal width (cm)": "petal_width",
    })
    res = diagnose_simpson_emm(
        ir, "sepal_length", "sepal_width",
        feature_cols=["species", "petal_length", "petal_width"],
        max_depth=2, min_support=0.10, n_bootstrap=199, seed=42,
    )
    # Pooled slope on Iris is -0.062 (p ~ 0.15, not significantly non-zero) -> AMALGAMATION_ALERT (masking), NOT false reversal!
    assert res["status"] == "AMALGAMATION_ALERT"
    assert res["p_global"] > 0.05
    # Verify equivalent partition listing includes BOTH species=setosa and petal_width<=0.67
    eq_all = [r.rule.equivalent_rules for r in res["top_q_shift"]]
    assert any(
        any("species=setosa" in s for s in eq) and any("petal_width<=" in s for s in eq)
        for eq in eq_all
    )


def test_regression_crossed_null_and_pure_nulls():
    """Review Check 1 regression: crossed null (grp_exp shifts X, independent grp_int shifts Y) must NOT inflate FPR."""
    n = 400
    hits_crossed = 0
    hits_intercept = 0
    hits_exposure = 0
    n_trials = 25
    for i in range(n_trials):
        rng = np.random.default_rng(10000 + i)
        a = rng.binomial(1, 0.5, n)
        b = rng.binomial(1, 0.5, n)
        noise = {f"bin_{j}": rng.binomial(1, 0.45, n) for j in range(3)}
        noise.update({f"num_{j}": rng.normal(size=n) for j in range(2)})

        # Crossed null (mu=1, delta=1) — previously fired 66.6%!
        x_c = 1.0 * a + rng.normal(0.0, 1.0, n)
        y_c = 1.0 + 1.0 * b + 0.8 * x_c + rng.normal(0.0, 1.0, n)
        df_c = pd.DataFrame({"X": x_c, "Y": y_c, "grp_exp": a, "grp_int": b, **noise})
        r_c = diagnose_simpson_emm(df_c, "X", "Y", max_depth=2, min_support=0.10, n_bootstrap=199, seed=i)
        hits_crossed += int(r_c["status"] != "NO_ALERT")

        # Pure intercept null (delta=4)
        x_i = rng.normal(0.0, 1.0, n)
        y_i = 1.0 + 4.0 * b + 0.8 * x_i + rng.normal(0.0, 1.0, n)
        df_i = pd.DataFrame({"X": x_i, "Y": y_i, "grp_int": b, **noise})
        r_i = diagnose_simpson_emm(df_i, "X", "Y", max_depth=2, min_support=0.10, n_bootstrap=199, seed=i)
        hits_intercept += int(r_i["status"] != "NO_ALERT")

        # Pure exposure null (mu=3)
        x_e = 3.0 * a + rng.normal(0.0, 1.0, n)
        y_e = 1.0 + 0.8 * x_e + rng.normal(0.0, 1.0, n)
        df_e = pd.DataFrame({"X": x_e, "Y": y_e, "grp_exp": a, **noise})
        r_e = diagnose_simpson_emm(df_e, "X", "Y", max_depth=2, min_support=0.10, n_bootstrap=199, seed=i)
        hits_exposure += int(r_e["status"] != "NO_ALERT")

    assert hits_crossed <= 3    # <= 12% (typically 0/25) vs 66.6% before!
    assert hits_intercept <= 3  # typically 0/25
    assert hits_exposure <= 3   # typically 0/25


def test_regression_zero_within_slope_no_false_reversal():
    """Review Check 2 regression: strong confounding with true within-group slope = 0.0 -> AMALGAMATION, 0% REVERSAL."""
    amalg_hits = 0
    rev_hits = 0
    n_trials = 25
    for i in range(n_trials):
        rng = np.random.default_rng(20000 + i)
        n = 400
        g = rng.binomial(1, 0.5, n)
        x = 2.5 * g + rng.normal(0.0, 0.8, n)
        y = 4.0 * g + 0.0 * x + rng.normal(0.0, 1.0, n)
        df = pd.DataFrame({
            "X": x, "Y": y,
            "site": np.where(g == 1, "G1", "G0"),
            "b0": rng.binomial(1, 0.45, n),
            "n0": rng.normal(size=n),
        })
        res = diagnose_simpson_emm(df, "X", "Y", max_depth=2, min_support=0.10, n_bootstrap=199, seed=i)
        amalg_hits += int(res["status"] == "AMALGAMATION_ALERT")
        rev_hits += int(res["status"] == "SIMPSON_REVERSAL_ALERT")

    assert amalg_hits == n_trials
    assert rev_hits == 0


def test_k12_multilevel_categorical_confounder_detected():
    """Review Issue 3 regression: 12 equal groups (8.3% each < 10% binary cutoff) detected via native K-way partition."""
    rng = np.random.default_rng(77)
    n = 480
    g = np.repeat(np.arange(12), n // 12)
    mu = np.linspace(-2.4, 2.4, 12)
    al = np.linspace(4.8, -4.8, 12)
    x = mu[g] + rng.normal(0.0, 0.75, n)
    y = al[g] + 0.9 * x + rng.normal(0.0, 0.85, n)
    df = pd.DataFrame({"X": x, "Y": y, "site": [f"S{k}" for k in g], "b0": rng.binomial(1, 0.5, n)})
    res = diagnose_simpson_emm(df, "X", "Y", max_depth=2, min_support=0.10, n_bootstrap=199, seed=42)
    assert res["status"] == "SIMPSON_REVERSAL_ALERT"
    assert res["top_q_shift"][0].rule.rule_id == "site [12-way]"
    assert res["top_q_shift"][0].n_valid_strata == 12


def test_depth3_conjunction_recovery():
    """Verify arbitrary max_depth >= 3 discovers a 3-feature conjunction cleanly via 2^3 cross-classification."""
    rng = np.random.default_rng(1234)
    n = 500
    a1 = rng.binomial(1, 0.72, size=n)
    a2 = rng.binomial(1, 0.72, size=n)
    a3 = rng.binomial(1, 0.72, size=n)
    z3 = (a1 == 1) & (a2 == 1) & (a3 == 1)
    x = np.where(z3, 2.4, -2.4) + rng.normal(0.0, 0.8, size=n)
    y = np.where(z3, -4.8, 4.8) + 0.95 * x + rng.normal(0.0, 0.8, size=n)
    df = pd.DataFrame({"x": x, "y": y, "a1": a1, "a2": a2, "a3": a3, "n1": rng.binomial(1, 0.5, n)})

    res_d3 = diagnose_simpson_emm(df, "x", "y", max_depth=3, n_bootstrap=199, seed=42)
    assert res_d3["status"] == "SIMPSON_REVERSAL_ALERT"
    assert set(res_d3["top_q_shift"][0].rule.columns) == {"a1", "a2", "a3"}
    assert res_d3["top_q_shift"][0].rule.depth == 3


def test_penguins_visible_hidden_post_reml_and_cli(capsys):
    """End-to-end check on Palmer Penguins (visible, hidden, post-REML) + CLI + missing-row & binary warnings."""
    pg_path = Path(__file__).resolve().parent.parent / "data" / "penguins.csv"
    if not pg_path.exists():
        return
    raw_pg = pd.read_csv(pg_path)
    res_vis = diagnose_simpson_emm(
        raw_pg, "bill_length_mm", "bill_depth_mm",
        feature_cols=["species", "island", "sex", "flipper_length_mm", "body_mass_g"],
        max_depth=2, n_bootstrap=199, seed=42,
    )
    assert res_vis["n_dropped"] > 0 and len(res_vis["warnings"]) >= 1
    assert res_vis["status"] == "SIMPSON_REVERSAL_ALERT"
    assert "species" in res_vis["top_q_shift"][0].rule.columns

    # Post-REML nested sex attenuation
    pg = raw_pg.dropna().reset_index(drop=True)
    fit = cross_fit_double_residualize(
        pg["bill_length_mm"].to_numpy(float),
        pg["bill_depth_mm"].to_numpy(float),
        groups=pg["species"].to_numpy(),
        random_state=42,
    )
    pg_post = pg.assign(xt=fit.x_tilde, yt=fit.y_tilde)
    res_post = diagnose_simpson_emm(
        pg_post, "xt", "yt",
        feature_cols=["island", "sex", "flipper_length_mm", "body_mass_g"],
        max_depth=1, n_bootstrap=199, seed=42,
    )
    assert res_post["status"] == "AMALGAMATION_ALERT"
    assert "sex" in res_post["top_q_shift"][0].rule.columns

    # Binary outcome warning check
    df_bin = pg.assign(y_bin=(pg["bill_depth_mm"] > pg["bill_depth_mm"].median()).astype(int))
    res_bin = diagnose_simpson_emm(df_bin, "bill_length_mm", "y_bin", feature_cols=["species"], max_depth=1, n_bootstrap=49)
    assert any("Binary 0/1 outcome" in w for w in res_bin["warnings"])

    # CLI smoke test
    rc = cli_main([str(pg_path), "--x", "bill_length_mm", "--y", "bill_depth_mm", "--hide", "species", "--depth", "2", "--boot", "99"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "AMALGAMATION_ALERT" in out or "SIMPSON_REVERSAL_ALERT" in out
    assert "Config:" in out
    assert "WARNING: Dropped" in out
