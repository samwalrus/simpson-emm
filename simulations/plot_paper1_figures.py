"""Generate publication-quality figures for Paper 1:
'When the Whole Disagrees with Its Parts: Exceptional Model Mining as a Diagnostic for Simpson's Paradox'
"""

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

from simpson_emm.mixed_nuisance import cross_fit_double_residualize

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
OUT_DIR = ROOT_DIR / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 10.8,
        "axes.labelsize": 9.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 150,
    }
)


def plot_p1_fig1_geometry() -> Path:
    """Fig 1: Proposition 1 Geometry — Pure Effect Mod vs 2-Group Simpson vs 3-Group Binary Split."""
    rng = np.random.default_rng(42)
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.5))

    # (a) Pure Effect Modification (balanced X -> pooled lies strictly between parts!)
    ax = axes[0]
    n = 300
    s = rng.binomial(1, 0.40, n).astype(bool)
    x = rng.normal(0.0, 1.1, n)
    y = 1.0 + np.where(s, 1.8, 0.2) * x + rng.normal(0.0, 0.75, n)
    ax.scatter(x[~s], y[~s], s=18, alpha=0.50, color="#78909C", label=r"$\neg S$ ($\hat{\beta}_{\neg S}=+0.23$)")
    ax.scatter(x[s], y[s], s=18, alpha=0.65, color="#1E88E5", label=r"$S$ ($\hat{\beta}_S=+1.82$)")
    xs = np.linspace(x.min(), x.max(), 40)
    for m, col, ls, lbl in [(s, "#1565C0", "-", None), (~s, "#455A64", "-", None)]:
        b, a = np.polyfit(x[m], y[m], 1)
        ax.plot(xs, a + b * xs, color=col, ls=ls, lw=2.2)
    bd, ad = np.polyfit(x, y, 1)
    ax.plot(xs, ad + bd * xs, color="black", ls="--", lw=2.3, label=fr"Pooled $\hat{{\beta}}_D={bd:+.2f}$ (between!)")
    ax.set_title("(a) Ordinary Effect Modification\n" + r"($Q_{\mathrm{Rev}}=0,\; Q_{\mathrm{Shift}}=0$; Conv. EMM fires!)")
    ax.set_xlabel("Exposure X")
    ax.set_ylabel("Outcome Y")
    ax.legend(fontsize=7.8, loc="upper left", frameon=True)

    # (b) Composite 2-Stratum Simpson's Paradox (both sides reverse sign!)
    ax = axes[1]
    a1 = rng.binomial(1, 0.65, n)
    a2 = rng.binomial(1, 0.65, n)
    z = (a1 == 1) & (a2 == 1)
    x2 = np.where(z, 2.2, -2.2) + rng.normal(0.0, 0.85, n)
    y2 = np.where(z, -4.5, 4.5) + 0.95 * x2 + rng.normal(0.0, 0.85, n)
    ax.scatter(x2[~z], y2[~z], s=18, alpha=0.55, color="#FB8C00", label=r"$\neg(a_1 \wedge a_2)$")
    ax.scatter(x2[z], y2[z], s=18, alpha=0.65, color="#43A047", label=r"$a_1=1 \wedge a_2=1$")
    for m, col in [(z, "#2E7D32"), (~z, "#E65100")]:
        b, a = np.polyfit(x2[m], y2[m], 1)
        xg = np.linspace(x2[m].min(), x2[m].max(), 30)
        ax.plot(xg, a + b * xg, color=col, lw=2.3)
    bd2, ad2 = np.polyfit(x2, y2, 1)
    xs2 = np.linspace(x2.min(), x2.max(), 40)
    ax.plot(xs2, ad2 + bd2 * xs2, color="black", ls="--", lw=2.3, label=fr"Pooled $\hat{{\beta}}_D={bd2:+.2f}$ (reversed!)")
    ax.set_title("(b) Composite Depth-2 Simpson's Paradox\n" + r"(Both sides $+0.95 > 0 > \hat{\beta}_D$; $Q_{\mathrm{Rev}}, Q_{\mathrm{Shift}}$ fire)")
    ax.set_xlabel("Exposure X")
    ax.set_ylabel("Outcome Y")
    ax.legend(fontsize=7.8, loc="upper right", frameon=True)

    # (c) 3-Group Simpson's Paradox (why binary Q_Rev misses while Q_Shift hits 100%!)
    ax = axes[2]
    g = np.repeat([0, 1, 2], n // 3)
    x3 = np.array([-2.2, 0.0, 2.2])[g] + rng.normal(0.0, 0.7, n)
    y3 = np.array([4.5, 0.0, -4.5])[g] + 0.90 * x3 + rng.normal(0.0, 0.8, n)
    s0 = g == 0
    ax.scatter(x3[s0], y3[s0], s=18, alpha=0.65, color="#1E88E5", label=r"$S = \mathrm{Site\,0}$")
    ax.scatter(x3[~s0], y3[~s0], s=18, alpha=0.55, color="#E53935", label=r"$\neg S = \{\mathrm{Site\,1, 2}\}$")
    b_s0, a_s0 = np.polyfit(x3[s0], y3[s0], 1)
    b_c0, a_c0 = np.polyfit(x3[~s0], y3[~s0], 1)
    bd3, ad3 = np.polyfit(x3, y3, 1)
    for m, col, b_v, a_v, lbl in [
        (s0, "#1565C0", b_s0, a_s0, fr"$\hat{{\beta}}_S={b_s0:+.2f} > \hat{{\beta}}_D$"),
        (~s0, "#B71C1C", b_c0, a_c0, fr"$\hat{{\beta}}_{{\neg S}}={b_c0:+.2f} > \hat{{\beta}}_D$ (still $<0$!)"),
    ]:
        xg = np.linspace(x3[m].min(), x3[m].max(), 30)
        ax.plot(xg, a_v + b_v * xg, color=col, lw=2.3, label=lbl)
    xs3 = np.linspace(x3.min(), x3.max(), 40)
    ax.plot(xs3, ad3 + bd3 * xs3, color="black", ls="--", lw=2.3, label=fr"Pooled $\hat{{\beta}}_D={bd3:+.2f}$")
    ax.set_title("(c) 3-Group Binary Split: $Q_{\\mathrm{Shift}}$ vs. $Q_{\\mathrm{Rev}}$\n" + r"($\hat{\beta}_{\neg S}$ stays $<0$ yet BOTH $> \hat{\beta}_D$!)")
    ax.set_xlabel("Exposure X")
    ax.set_ylabel("Outcome Y")
    ax.legend(fontsize=7.3, loc="upper right", frameon=True)

    fig.tight_layout()
    out = OUT_DIR / "p1_fig1_geometry_vs_em.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_p1_fig2_synthetic(summary: dict) -> Path:
    """Fig 2: Synthetic Diagnostic Evaluation (Sensitivity/FPR, Confounding Sweep, Search-Space Sweep)."""
    syn = summary["synthetic"]
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.7))

    # (a) Key Regimes Bar Comparison with 95% Clopper-Pearson CIs (including composite-null ablation!)
    ax = axes[0]
    reg_keys = [
        ("S1_linear_null_b08", "Linear\nNull"),
        ("S2c_intercept_null_d4", "Int. Null\n(Δ=4)"),
        ("S2d_exposure_null_m3", "Exp. Null\n(μ=3)"),
        ("S3_ordinary_effect_mod", "Effect\nMod."),
        ("S5_hidden_group_proxies", "Hidden\nProxies"),
        ("S6_composite_conjunction", "Depth-2\nConj."),
    ]
    x = np.arange(len(reg_keys))
    w = 0.20
    methods = [
        ("conv_emm_p05", "Conv. EMM (p≤.05)", "#78909C"),
        ("q_shift_d2_resid_p05", r"$Q_{\mathrm{Shift}}$ Resid-Only", "#E53935"),
        ("q_rev_d2_p05", r"$Q_{\mathrm{Rev}}$ IUT (p≤.05)", "#1E88E5"),
        ("q_shift_d2_p05", r"$Q_{\mathrm{Shift}}$ IUT (p≤.05)", "#43A047"),
    ]
    for idx, (mkey, mlbl, mcol) in enumerate(methods):
        vals = [syn[rk]["rates_pct"][mkey] for rk, _ in reg_keys]
        lo = [max(0.0, vals[j] - syn[rk]["ci_95_pct"][mkey][0]) for j, (rk, _) in enumerate(reg_keys)]
        hi = [max(0.0, syn[rk]["ci_95_pct"][mkey][1] - vals[j]) for j, (rk, _) in enumerate(reg_keys)]
        ax.bar(x + (idx - 1.5) * w, vals, width=w, color=mcol, label=mlbl, yerr=[lo, hi], capsize=2.2, error_kw={"lw": 0.9})
    ax.axhline(5.0, color="black", ls="--", lw=1.1, label=r"Nominal $\alpha=5\%$")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in reg_keys], fontsize=8.0)
    ax.set_ylim(0, 134)
    ax.set_ylabel("Alert Rate % (95% Clopper–Pearson CI)")
    ax.set_title("(a) Composite-Null Calibration & Sensitivity")
    ax.legend(fontsize=6.8, loc="upper center", ncol=2, frameon=True)

    # (b) 3-Group Confounding Strength Sweep (rho = 0.5, 1.0, 1.5, 2.0)
    ax = axes[1]
    rhos = [0.5, 1.0, 1.5, 2.0]
    rkeys = ["S4a_simpson_weak_rho05", "S4b_simpson_mod_rho10", "S4c_simpson_strong_rho15", "S4d_simpson_vstrong_rho20"]
    for mkey, mlbl, mcol, mk, ls, zo in [
        ("single_col_z2", "1-Col Multi-Stratum (z≥2)", "#FB8C00", "s", "-", 4),
        ("q_shift_d2_p05", r"$Q_{\mathrm{Shift}}$ D2 (IUT p≤.05)", "#43A047", "o", "--", 6),
        ("conv_emm_p05", "Conv. EMM (p≤.05)", "#78909C", "^", "-", 3),
        ("q_rev_d2_p05", r"Binary $Q_{\mathrm{Rev}}$ D2 (IUT p≤.05)", "#1E88E5", "D", "-", 5),
    ]:
        ys = [syn[k]["rates_pct"][mkey] for k in rkeys]
        ax.plot(rhos, ys, marker=mk, lw=2.3, ls=ls, markersize=6.5, color=mcol, label=mlbl, zorder=zo)
    ax.set_xlabel(r"3-Group Confounding Strength $\rho$")
    ax.set_ylabel("Detection Rate (% of 50 cohorts)")
    ax.set_ylim(-5, 110)
    ax.set_xticks(rhos)
    ax.set_title("(b) 3-Group Simpson Sweep: Why $Q_{\\mathrm{Shift}}$ Wins")
    ax.legend(fontsize=7.8, loc="center right", frameon=True)

    # (c) Search-Space Complexity Sweep under Weak-Slope Null (95 -> 7,850 partitions)
    ax = axes[2]
    sw = syn["S7_search_space_sweep"]
    pkeys = ["p_4", "p_10", "p_20", "p_32"]
    n_parts = [sw[k]["mean_partitions_d2"] for k in pkeys]
    for mkey, mlbl, mcol, mk in [
        ("conv_emm_p05", "Conv. EMM (perm. p≤.05)", "#78909C", "^"),
        ("q_rev_d2_p05", r"$Q_{\mathrm{Rev}}$ D2 (IUT p≤.05)", "#1E88E5", "D"),
        ("q_shift_d2_p05", r"$Q_{\mathrm{Shift}}$ D2 (IUT p≤.05)", "#43A047", "o"),
    ]:
        ys = [sw[k]["rates_pct"][mkey] for k in pkeys]
        lo = [max(0.0, ys[j] - sw[k]["ci_95_pct"][mkey][0]) for j, k in enumerate(pkeys)]
        hi = [max(0.0, sw[k]["ci_95_pct"][mkey][1] - ys[j]) for j, k in enumerate(pkeys)]
        ax.errorbar(n_parts, ys, yerr=[lo, hi], marker=mk, lw=2.0, capsize=3.5, color=mcol, label=mlbl)
    ax.axhline(5.0, color="black", ls="--", lw=1.2, label=r"Nominal $\alpha=5\%$")
    ax.set_xscale("log")
    ax.set_ylim(-1, 25)
    ax.set_xlabel("Distinct Depth-2 Candidate Partitions (log scale)")
    ax.set_ylabel("False-Alarm Rate % (95% CI)")
    ax.set_title(r"(c) Search-Space Scaling Under Weak Null ($\beta_0=0.05$)")
    ax.legend(fontsize=7.6, loc="upper right", frameon=True)

    fig.tight_layout()
    out = OUT_DIR / "p1_fig2_synthetic_diagnostic.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_p1_fig3_real(summary: dict) -> Path:
    """Fig 3: Palmer Penguins Hidden-Species Discovery, Post-Mixed-Model Attenuation & 6-Dataset Dashboard."""
    pg = pd.read_csv(DATA_DIR / "penguins.csv").dropna().reset_index(drop=True)
    x = pg["bill_length_mm"].to_numpy(float)
    y = pg["bill_depth_mm"].to_numpy(float)

    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.7))

    # (a) Palmer Penguins with species HIDDEN -> Depth-2 EMM finds Biscoe ∧ flipper > 209.4!
    ax = axes[0]
    m_sub = (pg["island"].to_numpy() == "Biscoe") & (pg["flipper_length_mm"].to_numpy() > 209.44)
    ax.scatter(x[~m_sub], y[~m_sub], s=20, alpha=0.55, color="#FB8C00", label=r"Complement ($\hat{\beta}_{\neg S}=+0.034$)")
    ax.scatter(x[m_sub], y[m_sub], s=22, alpha=0.70, color="#00897B", label=r"Biscoe $\wedge$ flipper>209.4 ($\hat{\beta}_S=+0.199$)")
    for m, col in [(m_sub, "#004D40"), (~m_sub, "#E65100")]:
        b, a = np.polyfit(x[m], y[m], 1)
        xg = np.linspace(x[m].min(), x[m].max(), 30)
        ax.plot(xg, a + b * xg, color=col, lw=2.3)
    bd, ad = np.polyfit(x, y, 1)
    xs = np.linspace(x.min(), x.max(), 40)
    ax.plot(xs, ad + bd * xs, color="black", ls="--", lw=2.3, label=fr"Pooled $\hat{{\beta}}_D={bd:+.3f}$")
    ax.set_title("(a) Penguins (Species HIDDEN!)\n" + r"Depth-2 $Q_{\mathrm{Shift}}=7.06$ ($p=0.002$) Reconstructs Gentoo")
    ax.set_xlabel("Bill Length (mm)")
    ax.set_ylabel("Bill Depth (mm)")
    ax.legend(fontsize=7.3, loc="upper right", frameon=True)

    # (b) Post-Species Mixed Model Check -> Q_Shift flags nested sex attenuation (no sign flip!)
    ax = axes[1]
    fit_sp = cross_fit_double_residualize(x, y, groups=pg["species"].to_numpy(), random_state=42)
    is_f = pg["sex"].astype(str).str.upper().to_numpy() == "FEMALE"
    ax.scatter(fit_sp.x_tilde[is_f], fit_sp.y_tilde[is_f], s=20, alpha=0.55, color="#EC407A", label=r"Female ($\hat{\beta}_S=+0.084$)")
    ax.scatter(fit_sp.x_tilde[~is_f], fit_sp.y_tilde[~is_f], s=20, alpha=0.55, color="#1E88E5", label=r"Male ($\hat{\beta}_{\neg S}=+0.053$)")
    xt = np.linspace(fit_sp.x_tilde.min(), fit_sp.x_tilde.max(), 40)
    ax.plot(xt, fit_sp.beta_0 * xt, color="black", ls="--", lw=2.2, label=fr"Species-Adj. Pooled ({fit_sp.beta_0:+.3f})")
    for m, col in [(is_f, "#C2185B"), (~is_f, "#1565C0")]:
        b, a = np.polyfit(fit_sp.x_tilde[m], fit_sp.y_tilde[m], 1)
        ax.plot(xt, a + b * xt, color=col, lw=2.2)
    ax.set_title("(b) After REML Species Adjustment\n" + r"$Q_{\mathrm{Rev}}=0$ ($p=1.0$), $Q_{\mathrm{Shift}}=4.33$ ($p=0.002$) Flags Sex")
    ax.set_xlabel(r"$\tilde{X} = \mathrm{BillLength} - \hat{m}_X(\mathrm{species})$")
    ax.set_ylabel(r"$\tilde{Y} = \mathrm{BillDepth} - \hat{m}_Y(\mathrm{species})$")
    ax.legend(fontsize=7.5, loc="upper left", frameon=True)

    # (c) 6-Dataset Real-World Diagnostic Dashboard (HC3 Q_Rev vs Q_Shift)
    ax = axes[2]
    rw = summary["real_world"]
    items = [
        ("penguins_visible", "Penguins (visible)"),
        ("penguins_hidden_species", "Penguins (hidden)"),
        ("penguins_post_species_reml", "Penguins (post-REML)"),
        ("iris_visible", "Iris (visible)"),
        ("iris_hidden_species", "Iris (hidden)"),
        ("statlog_heart", "Statlog Heart"),
        ("pima_diabetes", "Pima Diabetes"),
        ("adult_income", "Adult Income"),
        ("ehr_procedures", "Diabetes EHR (8k)"),
    ]
    y_pos = np.arange(len(items))
    h = 0.36
    q_revs = [rw[k]["q_rev_d2_top5"][0]["q_rev_hc3"] if rw[k]["q_rev_d2_top5"] else 0.0 for k, _ in items]
    q_shfs = [rw[k]["q_shift_d2_top5"][0]["q_shift_hc3"] if rw[k]["q_shift_d2_top5"] else 0.0 for k, _ in items]
    p_shfs = [rw[k]["cal_q_shift_d2"]["p"] for k, _ in items]

    ax.barh(y_pos - h / 2, q_revs, height=h, color="#1E88E5", label=r"Max $Q_{\mathrm{Rev}}$ (Sign Reversal)")
    ax.barh(y_pos + h / 2, q_shfs, height=h, color="#43A047", label=r"Max $Q_{\mathrm{Shift}}$ (Two-Sided Shift)")
    for yp, qs, ps in zip(y_pos, q_shfs, p_shfs):
        tag = f"p={ps:.3f}" if ps >= 0.01 else "p=.002*"
        ax.text(qs + 0.18, yp + h / 2, tag, va="center", ha="left", fontsize=7.2, color="#1B5E20" if ps <= 0.05 else "#546E7A")
    ax.set_yticks(y_pos)
    ax.set_yticklabels([lbl for _, lbl in items], fontsize=8.3)
    ax.invert_yaxis()
    ax.set_xlim(0, 12.2)
    ax.set_xlabel("Max Diagnostic Score (HC3 z-units)")
    ax.set_title("(c) Real-World Diagnostic Suite (IUT B=499)")
    ax.legend(fontsize=7.4, loc="lower right", frameon=True)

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
    print("Generated Paper 1 figures:")
    for p in paths:
        print(f"  {p}")


if __name__ == "__main__":
    main()
