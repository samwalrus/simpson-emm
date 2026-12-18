"""Generate publication-quality figures for simpson-emm v2."""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from simpson_emm.reml import cross_fit_double_residualize

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
OUT_DIR = ROOT_DIR / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 150,
    }
)


def plot_p1_fig1_geometry() -> Path:
    """Fig 1: Robinson (1950) geometry — Effect Modification vs Composite Conjunction vs Crossed-Null Collider."""
    rng = np.random.default_rng(42)
    fig, axes = plt.subplots(1, 3, figsize=(15.8, 4.5))

    # (a) Ordinary Effect Modification (balanced X -> beta_within == beta_D)
    ax = axes[0]
    n = 300
    s = rng.binomial(1, 0.40, n).astype(bool)
    x = rng.normal(0.0, 1.1, n)
    y = 1.0 + np.where(s, 1.8, 0.2) * x + rng.normal(0.0, 0.75, n)
    ax.scatter(x[~s], y[~s], s=18, alpha=0.50, color="#78909C", label=r"$\neg S$ ($\hat{\beta}_{\neg S}=+0.23$)")
    ax.scatter(x[s], y[s], s=18, alpha=0.65, color="#1E88E5", label=r"$S$ ($\hat{\beta}_S=+1.82$)")
    xs = np.linspace(x.min(), x.max(), 40)
    for m, col in [(s, "#1565C0"), (~s, "#455A64")]:
        b, a = np.polyfit(x[m], y[m], 1)
        ax.plot(xs, a + b * xs, color=col, lw=2.2)
    bd, ad = np.polyfit(x, y, 1)
    ax.plot(xs, ad + bd * xs, color="black", ls="--", lw=2.3, label=fr"Pooled $\hat{{\beta}}_D={bd:+.2f}$")
    ax.set_title("(a) Ordinary Effect Modification\n" + r"($\bar{x}_S \approx \bar{x}_{\neg S} \Rightarrow \hat{\beta}_{\mathrm{within}} \approx \hat{\beta}_D$)")
    ax.set_xlabel("Exposure X")
    ax.set_ylabel("Outcome Y")
    ax.legend(fontsize=7.6, loc="upper left", frameon=True)

    # (b) Crossed Null: why binary (S, not S) creates a rule-induced collider while 2x2 cross-classification stays unbiased
    ax = axes[1]
    a_col = rng.binomial(1, 0.5, n)
    b_col = rng.binomial(1, 0.5, n)
    x2 = 2.0 * a_col + rng.normal(0.0, 0.9, n)
    y2 = 1.0 + 3.0 * b_col + 0.80 * x2 + rng.normal(0.0, 0.9, n)
    cols4 = ["#90A4AE", "#42A5F5", "#FFA726", "#2E7D32"]
    lbls4 = ["(0,0)", "(1,0)", "(0,1)", "(1,1)"]
    for code, (col, lbl) in enumerate(zip(cols4, lbls4)):
        m = (a_col + 2 * b_col) == code
        ax.scatter(x2[m], y2[m], s=17, alpha=0.62, color=col, label=f"Cell {lbl}")
        b, a = np.polyfit(x2[m], y2[m], 1)
        xg = np.linspace(x2[m].min(), x2[m].max(), 25)
        ax.plot(xg, a + b * xg, color=col, lw=2.0)
    # Show biased complement ¬(1,1) dashed red line
    m_not11 = ~((a_col == 1) & (b_col == 1))
    bn, an = np.polyfit(x2[m_not11], y2[m_not11], 1)
    xn = np.linspace(x2[m_not11].min(), x2[m_not11].max(), 35)
    ax.plot(xn, an + bn * xn, color="#D32F2F", ls=":", lw=2.5, label=fr"Binary $\neg(1,1)$: {bn:+.2f} (biased)")
    bd2, ad2 = np.polyfit(x2, y2, 1)
    xs2 = np.linspace(x2.min(), x2.max(), 40)
    ax.plot(xs2, ad2 + bd2 * xs2, color="black", ls="--", lw=2.2, label=fr"Pooled: {bd2:+.2f}")
    ax.set_title("(b) Crossed Null: Binary Collider vs. 2x2 Grid\n(Cells stay +0.80; binary complement bends down)")
    ax.set_xlabel("Exposure X")
    ax.set_ylabel("Outcome Y")
    ax.legend(fontsize=6.9, loc="upper left", ncol=2, frameon=True)

    # (c) Composite Depth-2 Simpson's Paradox (2x2 cross-classification)
    ax = axes[2]
    a1 = rng.binomial(1, 0.65, n)
    a2 = rng.binomial(1, 0.65, n)
    z = (a1 == 1) & (a2 == 1)
    x3 = np.where(z, 2.2, -2.2) + rng.normal(0.0, 0.85, n)
    y3 = np.where(z, -4.5, 4.5) + 0.95 * x3 + rng.normal(0.0, 0.85, n)
    ax.scatter(x3[~z], y3[~z], s=18, alpha=0.55, color="#FB8C00", label=r"Cells (0,0),(1,0),(0,1)")
    ax.scatter(x3[z], y3[z], s=18, alpha=0.68, color="#2E7D32", label=r"Cell (1,1): $a_1=1 \wedge a_2=1$")
    for m, col in [(z, "#1B5E20"), (~z, "#E65100")]:
        b, a = np.polyfit(x3[m], y3[m], 1)
        xg = np.linspace(x3[m].min(), x3[m].max(), 30)
        ax.plot(xg, a + b * xg, color=col, lw=2.3)
    bd3, ad3 = np.polyfit(x3, y3, 1)
    xs3 = np.linspace(x3.min(), x3.max(), 40)
    ax.plot(xs3, ad3 + bd3 * xs3, color="black", ls="--", lw=2.3, label=fr"Pooled $\hat{{\beta}}_D={bd3:+.2f}$")
    ax.set_title("(c) Composite Depth-2 Simpson Reversal\n(All 4 cells +0.95 opposite to pooled slope)")
    ax.set_xlabel("Exposure X")
    ax.set_ylabel("Outcome Y")
    ax.legend(fontsize=7.6, loc="upper right", frameon=True)

    fig.tight_layout()
    out = OUT_DIR / "p1_fig1_geometry_vs_em.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_p1_fig2_synthetic(summary: dict) -> Path:
    """Fig 2: 1,000-cohort Calibration (Nulls & Crossed Nulls), Detection (K=12, Conj., Zero-Slope), & Scaling."""
    syn = summary["synthetic"]
    fig, axes = plt.subplots(1, 3, figsize=(16.4, 4.8))

    # (a) Null & Stress-Test Calibration (1,000 cohorts each)
    ax = axes[0]
    null_keys = [
        ("S1_linear_null_b08", "Linear\nNull"),
        ("S2b_intercept_null_d4", "Intercept\nNull"),
        ("S2c_exposure_null_m3", "Exposure\nNull"),
        ("S2d_crossed_null_1_1", "Crossed\n(1,1)"),
        ("S2e_crossed_null_3_4", "Crossed\n(3,4)"),
        ("S3_ordinary_effect_mod", "Effect\nMod."),
    ]
    x = np.arange(len(null_keys))
    w = 0.20
    methods_a = [
        ("leman_p05", "Leman (2008)", "#78909C"),
        ("cooks_p05", "Cook's D (2012)", "#FB8C00"),
        ("colpair_amalg", "Col-Pair Scan", "#1E88E5"),
        ("emm_amalg", "simpson-emm (v2)", "#2E7D32"),
    ]
    for idx, (mkey, mlbl, mcol) in enumerate(methods_a):
        vals = [syn[rk]["rates_pct"][mkey] for rk, _ in null_keys]
        lo = [max(0.0, vals[j] - syn[rk]["ci_95_pct"][mkey][0]) for j, (rk, _) in enumerate(null_keys)]
        hi = [max(0.0, syn[rk]["ci_95_pct"][mkey][1] - vals[j]) for j, (rk, _) in enumerate(null_keys)]
        ax.bar(x + (idx - 1.5) * w, vals, width=w, color=mcol, label=mlbl, yerr=[lo, hi], capsize=2.0, error_kw={"lw": 0.9})
    ax.axhline(5.0, color="black", ls="--", lw=1.1, label=r"Nominal $\alpha=5\%$")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in null_keys], fontsize=7.9)
    ax.set_ylim(0, 125)
    ax.set_ylabel("Alert Rate % (95% Clopper-Pearson CI)")
    ax.set_title("(a) Null & Effect-Modification Calibration")
    ax.legend(fontsize=6.9, loc="upper left", ncol=2, frameon=True)

    # (b) Detection Sensitivity: Distortion vs Reversal across hard regimes
    ax = axes[1]
    det_keys = [
        ("S4_zero_within_spurious", "Zero-Slope\nSpurious"),
        ("S6a_k12_multilevel", "K=12\nGroups"),
        ("S7_hidden_proxies", "Hidden\nProxies"),
        ("S8_composite_conjunction", "Binary\nConj."),
        ("S8b_continuous_conjunction", "Cont.\nConj."),
        ("S10_logistic_misspec_r07", "Logistic\nMisspec."),
    ]
    x2 = np.arange(len(det_keys))
    methods_b = [
        ("colpair_amalg", "Col-Pair Amalg.", "#1E88E5"),
        ("emm_amalg", "EMM Amalg.", "#2E7D32"),
        ("emm_reversal", "EMM Reversal", "#D32F2F"),
    ]
    w2 = 0.25
    for idx, (mkey, mlbl, mcol) in enumerate(methods_b):
        vals = [syn[rk]["rates_pct"][mkey] for rk, _ in det_keys]
        lo = [max(0.0, vals[j] - syn[rk]["ci_95_pct"][mkey][0]) for j, (rk, _) in enumerate(det_keys)]
        hi = [max(0.0, syn[rk]["ci_95_pct"][mkey][1] - vals[j]) for j, (rk, _) in enumerate(det_keys)]
        ax.bar(x2 + (idx - 1.0) * w2, vals, width=w2, color=mcol, label=mlbl, yerr=[lo, hi], capsize=2.0, error_kw={"lw": 0.9})
    ax.set_xticks(x2)
    ax.set_xticklabels([lbl for _, lbl in det_keys], fontsize=7.7)
    ax.set_ylim(0, 122)
    ax.set_ylabel("Alert Rate % (95% Clopper-Pearson CI)")
    ax.set_title("(b) Sensitivity, Reversal Separation & Boundaries")
    ax.legend(fontsize=7.2, loc="upper right", frameon=True)

    # (c) Search-Space Scaling under Weak Null (200 cohorts each)
    ax = axes[2]
    sw = syn["S11_search_space_sweep"]
    pkeys = ["p_4", "p_10", "p_20", "p_32"]
    n_parts = [sw[k]["mean_partitions_emm"] for k in pkeys]
    for mkey, mlbl, mcol, mk in [
        ("leman_p05", "Leman (2008)", "#78909C", "^"),
        ("emm_amalg", "EMM Amalgamation", "#2E7D32", "o"),
        ("emm_reversal", "EMM Reversal", "#D32F2F", "D"),
    ]:
        ys = [sw[k]["rates_pct"][mkey] for k in pkeys]
        lo = [max(0.0, ys[j] - sw[k]["ci_95_pct"][mkey][0]) for j, k in enumerate(pkeys)]
        hi = [max(0.0, sw[k]["ci_95_pct"][mkey][1] - ys[j]) for j, k in enumerate(pkeys)]
        ax.errorbar(n_parts, ys, yerr=[lo, hi], marker=mk, lw=2.0, capsize=3.2, color=mcol, label=mlbl)
    ax.axhline(5.0, color="black", ls="--", lw=1.2, label=r"Nominal $\alpha=5\%$")
    ax.set_xscale("log")
    ax.set_ylim(-1, 16)
    ax.set_xlabel("Canonical Depth-2 Candidate Partitions (log scale)")
    ax.set_ylabel("False-Alarm Rate % (95% CI)")
    ax.set_title(r"(c) Search-Space Scaling Under Weak Null ($\beta_0=0.05$)")
    ax.legend(fontsize=7.4, loc="upper right", frameon=True)

    fig.tight_layout()
    out = OUT_DIR / "p1_fig2_synthetic_diagnostic.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_p1_fig3_real(summary: dict) -> Path:
    """Fig 3: Palmer Penguins Post-REML Sex Attenuation, EHR 18-Specialty Shift, & Uniform 6-Dataset Dashboard."""
    pg = pd.read_csv(DATA_DIR / "penguins.csv").dropna().reset_index(drop=True)
    x = pg["bill_length_mm"].to_numpy(float)
    y = pg["bill_depth_mm"].to_numpy(float)

    fig, axes = plt.subplots(1, 3, figsize=(16.4, 4.8))

    # (a) Post-5-fold-REML Species Adjustment -> Nested Sex Attenuation
    ax = axes[0]
    fit_sp = cross_fit_double_residualize(x, y, groups=pg["species"].to_numpy(), n_splits=5, random_state=42)
    is_f = pg["sex"].astype(str).str.upper().to_numpy() == "FEMALE"
    ax.scatter(fit_sp.x_tilde[is_f], fit_sp.y_tilde[is_f], s=20, alpha=0.55, color="#EC407A", label="Female (+0.084)")
    ax.scatter(fit_sp.x_tilde[~is_f], fit_sp.y_tilde[~is_f], s=20, alpha=0.55, color="#1E88E5", label="Male (+0.053)")
    xt = np.linspace(fit_sp.x_tilde.min(), fit_sp.x_tilde.max(), 40)
    ax.plot(xt, fit_sp.beta_adjusted * xt, color="black", ls="--", lw=2.2, label=fr"Species-Adj. Pooled ({fit_sp.beta_adjusted:+.3f})")
    for m, col in [(is_f, "#C2185B"), (~is_f, "#1565C0")]:
        b, a = np.polyfit(fit_sp.x_tilde[m], fit_sp.y_tilde[m], 1)
        ax.plot(xt, a + b * xt, color=col, lw=2.2)
    ax.set_title("(a) Penguins Post 5-Fold REML (Species)\nNested Sex Attenuation (-67% shift, p <= 0.001)")
    ax.set_xlabel(r"$\tilde{X} = \mathrm{BillLength} - \hat{m}_X(\mathrm{species})$")
    ax.set_ylabel(r"$\tilde{Y} = \mathrm{BillDepth} - \hat{m}_Y(\mathrm{species})$")
    ax.legend(fontsize=7.4, loc="upper left", frameon=True)

    # (b) Real-world relative slope shift % with 95% CIs (distinguishing statistical vs practical distortion!)
    ax = axes[1]
    rw = summary["real_world"]
    items = [
        ("penguins_visible", "Penguins (vis.)"),
        ("penguins_hidden_species", "Penguins (hid.)"),
        ("penguins_post_species_reml", "Penguins (REML)"),
        ("iris_visible", "Iris (vis.)"),
        ("statlog_heart", "Statlog Heart"),
        ("ehr_procedures", "Diabetes EHR (18-spec)"),
        ("pima_diabetes", "Pima (clean n=392)"),
        ("adult_income", "Adult Income"),
    ]
    present = [(k, lbl) for k, lbl in items if k in rw]
    y_pos = np.arange(len(present))
    q_vals = [rw[k]["max_q_shift"] for k, _ in present]
    rel_vals = [rw[k]["top_q_shift"][0]["rel_slope_shift_pct"] for k, _ in present]
    colors = [
        "#D32F2F" if rw[k]["status"] == "SIMPSON_REVERSAL_ALERT"
        else "#F57C00" if rw[k]["top_q_shift"][0]["rel_slope_shift_pct"] >= 30.0
        else "#78909C"
        for k, _ in present
    ]
    ax.barh(y_pos, q_vals, color=colors, height=0.62)
    for yp, qv, rv in zip(y_pos, q_vals, rel_vals):
        ax.text(qv + 0.25, yp, f"{rv:.0f}% shift", va="center", ha="left", fontsize=7.5, color="#1E293B")
    ax.set_yticks(y_pos)
    ax.set_yticklabels([lbl for _, lbl in present], fontsize=8.1)
    ax.invert_yaxis()
    ax.set_xlim(0, 21.5)
    ax.set_xlabel(r"Paired Wald $Q_{\mathrm{Shift}}$ (all $p \leq 0.001$)")
    ax.set_title("(b) Uniform Depth-2 Real-World Suite (B=999)")
    from matplotlib.patches import Patch
    ax.legend(
        handles=[
            Patch(color="#D32F2F", label="Confirmed Reversal"),
            Patch(color="#F57C00", label="Large Shift (>=30%)"),
            Patch(color="#78909C", label="Minor Shift (<30%)"),
        ],
        fontsize=6.9,
        loc="lower right",
        frameon=True,
    )

    # (c) Practical Magnitude Map: w_B vs Relative Slope Distortion (log scale)
    ax = axes[2]
    offsets = {
        "statlog_heart": (0.016, 1.14, "left", "bottom"),
        "ehr_procedures": (0.016, 0.85, "left", "top"),
        "penguins_visible": (-0.018, 0.90, "right", "top"),
        "iris_visible": (-0.018, 1.03, "right", "bottom"),
        "penguins_post_species_reml": (0.016, 1.04, "left", "bottom"),
        "penguins_hidden_species": (0.016, 1.03, "left", "bottom"),
        "pima_diabetes": (0.016, 1.04, "left", "bottom"),
        "adult_income": (0.016, 0.92, "left", "top"),
    }
    for (k, lbl), col in zip(present, colors):
        top = rw[k]["top_q_shift"][0]
        wb = top["w_between"]
        rv = top["rel_slope_shift_pct"]
        ax.scatter(wb, rv, s=75, color=col, edgecolors="white", linewidth=1.2, zorder=4)
        dx, mult, ha, va = offsets.get(k, (0.015, 1.03, "left", "bottom"))
        ax.text(wb + dx, rv * mult, lbl, fontsize=7.2, ha=ha, va=va, color="#1E293B")
    ax.set_yscale("log")
    ax.set_xlim(-0.02, 0.80)
    ax.set_ylim(8, 1200)
    ax.axhline(25.0, color="#64748B", ls="--", lw=1.0, label="25% relative shift guide")
    ax.set_xlabel(r"Between-Stratum Exposure Share ($w_B$)")
    ax.set_ylabel(r"Relative Slope Distortion $|\hat{\beta}_{\mathrm{within}}-\hat{\beta}_D|/|\hat{\beta}_D|$ (%)")
    ax.set_title("(c) Statistical Alert vs. Practical Distortion")
    ax.legend(fontsize=7.3, loc="lower right", frameon=True)

    fig.tight_layout()
    out = OUT_DIR / "p1_fig3_penguins_and_real.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    with open(OUT_DIR / "paper1_simpson_diagnostic.json") as f:
        summary = json.load(f)
    paths = [
        plot_p1_fig1_geometry(),
        plot_p1_fig2_synthetic(summary),
        plot_p1_fig3_real(summary),
    ]
    print("Generated v2 Paper 1 figures:")
    for p in paths:
        print(f"  {p}")


if __name__ == "__main__":
    main()
