# `simpson-emm`

**When the Whole Disagrees with Its Parts: Exceptional Model Mining as a Diagnostic for Simpson's Paradox**

`simpson-emm` is a lightweight Python package, CLI, and single-file interactive web app that uses **Exceptional Model Mining (EMM)** to alert analysts when an aggregate linear regression slope $`Y \sim X`$ may be distorted — exaggerated, obscured, or reversed in sign — by **Simpson's Paradox** or the broader **Good–Mittal amalgamation paradox** (Good & Mittal, 1987), even when the responsible grouping structure is unknown or requires a conjunction of attributes ($`a_1 \wedge a_2`$).

- **Live Interactive Web Demo & Results Explorer:** **[Try it in your browser → https://samwalrus.github.io/simpson-emm/](https://samwalrus.github.io/simpson-emm/)** (or open [`docs/index.html`](docs/index.html) locally — zero server required).
- **Paper PDF:** [`paper/main.pdf`](paper/main.pdf) (source in [`paper/main.tex`](paper/main.tex)).

---

## Why `simpson-emm`?

When you fit a pooled linear regression $`Y \sim X`$ across a dataset, an unmodeled grouping variable can pull the aggregate slope $`\hat{\beta}_D`$ strictly outside the range $`[\min(\hat{\beta}_S, \hat{\beta}_{\neg S}),\, \max(\hat{\beta}_S, \hat{\beta}_{\neg S})]`$ of its subpopulation slopes:

| Pooled $`\beta_D`$ | Subgroup $`\beta_S`$ | Complement $`\beta_{\neg S}`$ | Outside range? | Detected by | Interpretation |
|---:|---:|---:|:---:|---|---|
| `+0.8` | `-0.3` | `-0.5` | Yes | `Q_Rev` & `Q_Shift` | Classical Simpson sign reversal |
| `+0.8` | `+0.1` | `+0.2` | Yes | `Q_Shift` | Aggregation exaggerates relationship |
| `+0.1` | `+0.7` | `+0.9` | Yes | `Q_Shift` | Aggregation obscures relationship |
| `+0.8` | `0.0` | `0.0` | Yes | `Q_Shift` | Spurious pooled trend |
| `+0.8` | `+0.2` | `+1.4` | **No** | **Neither (`0`)** | Ordinary effect modification (heterogeneity) |

`simpson-emm` searches atomic (depth-1) and conjunctive (up to any chosen `max_depth`, e.g. $`a_1 \wedge a_2`$ or $`a_1 \wedge a_2 \wedge a_3`$) symbolic partitions $`(S, \neg S)`$ and scores each partition using:
- **`Q_Rev(S)`** — scale-invariant, complement-symmetric score for **classical two-sided sign reversals** ($`\mathrm{sign}(\hat{\beta}_S) = \mathrm{sign}(\hat{\beta}_{\neg S}) \neq \mathrm{sign}(\hat{\beta}_D)`$).
- **`Q_Shift(S)`** — scale-invariant, complement-symmetric score for **general Good–Mittal amalgamation paradoxes** (both $`\hat{\beta}_S`$ and $`\hat{\beta}_{\neg S}`$ strictly above or strictly below $`\hat{\beta}_D`$), catching multi-group ($`K \ge 3`$) paradoxes and non-reversing distortion.
- **Composite-Null Intersection–Union Calibration (`p_amalg`)** — pairs residual permutation ($`p_{\mathrm{resid}}`$) with exposure permutation ($`p_{\mathrm{exp}}`$, which preserves arbitrary group intercept differences $`f(W)`$) and reports $`p_{\mathrm{amalg}} = \max(p_{\mathrm{resid}}, p_{\mathrm{exp}})`$, preventing false alarms under pure group-intercept shifts, pure exposure shifts, ordinary effect modification, and large depth-2 search spaces.

---

## Installation

```bash
git clone https://github.com/samwalrus/simpson-emm.git
cd simpson-emm
pip install -e .
```

Requires Python ≥ 3.9, `numpy`, `scipy`, `pandas`, `scikit-learn`, and `matplotlib`.

---

## Quick Start

### 1. Command-Line Interface (`simpson-emm`)

Run directly on any CSV file. For example, on **Palmer Penguins** with the true `species` column **hidden** (`--hide species`):

```bash
simpson-emm data/penguins.csv \
  --x bill_length_mm \
  --y bill_depth_mm \
  --hide species \
  --depth 2 \
  --perms 199
```

Example output:

```text
Dataset: data/penguins.csv (n=333, depth<=2, partitions=87)
Target:  bill_depth_mm ~ bill_length_mm   |   Pooled OLS slope beta_D = -0.0823
Status:  SIMPSON_REVERSAL_ALERT
Q_Rev   IUT p_amalg = 0.0050 (p_resid=0.0050, p_exp=0.0050, max OLS z=3.58)
Q_Shift IUT p_amalg = 0.0050 (p_resid=0.0050, p_exp=0.0050, max OLS z=6.32)

Top partitions by Q_Shift (General Amalgamation Paradox):
Rank  Rule                                         Sup   beta_S  beta_~S   w_B  |dBeta|  Q_Rev Q_Shft
   1  island=Biscoe ∧ flipper_length_mm>209.44    0.32  +0.1988  +0.0336  0.23   0.1373   2.05   7.06
   2  flipper_length_mm>209.44 ∧ body_mass_g>405  0.32  +0.2317  +0.0280  0.25   0.1381   1.67   6.56
   3  flipper_length_mm>209.44                    0.33  +0.2221  +0.0267  0.26   0.1362   1.57   6.43
```

Without ever seeing `species`, depth-2 EMM automatically reconstructs Gentoo penguins via `island=Biscoe ∧ flipper_length_mm>209.44`.

CLI options:
- `--x`, `--y`: numeric exposure and outcome column names (required).
- `--features COL1 COL2 ...`: optional explicit list of descriptor columns to search (defaults to all other columns).
- `--hide COL1 ...`: columns to exclude from the search.
- `--depth INT`: maximum number of features per rule / conjunction depth (any integer ≥ 1, default `2`; e.g. `--depth 3` searches up to 3-feature conjunctions).
- `--max-candidates INT`: safety cap on candidate rules for deeper searches (default `10000`; `0` for unlimited).
- `--min-support FLOAT`: minimum subgroup support fraction (default `0.08`).
- `--perms INT`: permutations per branch for `p_amalg` (default `199`; use `499` for publication runs).

---

### 2. Python API

#### One-call diagnostic (`diagnose_simpson_emm`)

```python
import pandas as pd
from simpson_emm import diagnose_simpson_emm

df = pd.read_csv("data/penguins.csv").dropna()

res = diagnose_simpson_emm(
    df,
    x_col="bill_length_mm",
    y_col="bill_depth_mm",
    feature_cols=["island", "sex", "flipper_length_mm", "body_mass_g"],  # species hidden!
    max_depth=2,          # set to 1, 2, 3, ... for max features per rule
    n_permutations=199,
)

print(res["status"], f"beta_D={res['beta_global']:+.4f}")
print("Q_Shift IUT p_amalg:", res["cal_q_shift"].p_value)
print("Q_Rev   IUT p_amalg:", res["cal_q_rev"].p_value)

for r in res["top_q_shift"][:3]:
    print(
        f"{r.rule.rule_id:45s}  beta_S={r.beta_sub:+.3f}  beta_~S={r.beta_comp:+.3f}  "
        f"w_B={r.w_between:.2f}  Q_Shift={r.q_shift:.2f}  Q_Rev={r.q_rev:.2f}"
    )
```

#### Lower-level API (custom pools, conventional EMM signatures, & post-REML re-audits)

```python
from simpson_emm import (
    build_candidate_pool,
    score_simpson_emm,
    calibrate_simpson_emm,
    analyze_conventional_emm_signatures,
    cross_fit_double_residualize,
)

x = df["bill_length_mm"].to_numpy(float)
y = df["bill_depth_mm"].to_numpy(float)

# 1. Inspect standard regression EMM top-5 signatures (RQ1)
pool = build_candidate_pool(df, ["species", "island", "sex", "flipper_length_mm", "body_mass_g"], max_depth=1)
rq1 = analyze_conventional_emm_signatures(x, y, pool, top_k=5)
print("Conventional EMM top-5 two-sided reversals:", rq1["n_two_sided_reversals"])

# 2. Score & calibrate Q_Shift / Q_Rev directly (RQ2–RQ3)
top_shift = score_simpson_emm(x, y, pool, rank_by="q_shift", use_hc3=True)
cal_shift = calibrate_simpson_emm(x, y, pool, metric="q_shift", n_permutations=499, mode="intersection_union")
print("p_amalg:", cal_shift.p_value, "(p_resid:", cal_shift.p_resid, "p_exp:", cal_shift.p_exp, ")")

# 3. Re-audit after fitting a mixed-effects model on `species` -> flags nested `sex` attenuation!
fit = cross_fit_double_residualize(x, y, groups=df["species"].to_numpy(), random_state=42)
pool_post = build_candidate_pool(df, ["island", "sex", "flipper_length_mm", "body_mass_g"], max_depth=1)
top_post = score_simpson_emm(fit.x_tilde, fit.y_tilde, pool_post, rank_by="q_shift", use_hc3=True)
print("Post-REML top nested amalgamation rule:", top_post[0].rule.rule_id, "Q_Shift=", round(top_post[0].q_shift, 2))
```

---

## How to Interpret Diagnostic Results

An alert from `simpson-emm` is an **exploratory warning**, not an automatic instruction to condition on the flagged rule. Follow three steps:

1. **Read statistical calibration together with practical magnitude:**
   - Check $`p_{\mathrm{amalg}} = \max(p_{\mathrm{resid}}, p_{\mathrm{exp}}) \le 0.05`$.
   - Check the **between-part exposure share** `w_B` and **slope distortion** `|beta_within - beta_global|` from Proposition 1 ($`\hat{\beta}_D = w_S \hat{\beta}_S + w_{\neg S} \hat{\beta}_{\neg S} + w_B \hat{\beta}_{\mathrm{between}}`$). On large datasets, a tiny shift (e.g., Pima Diabetes: `w_B = 0.08`, 12% slope change) can reach $`p_{\mathrm{amalg}} = 0.002`$ without being practically important, whereas Statlog Heart (`w_B = 0.21`, 47% slope drop) is substantively meaningful.
2. **Verify the causal role before adjusting:**
   - Statistical amalgamation shifts cannot separate a **pre-exposure confounder** (e.g., species, hospital, baseline severity) from a **post-outcome Berkson collider** ($`X \to Z \leftarrow Y`$). **Never condition on a collider.**
3. **Fit a mixed-effects or stratified model and re-audit:**
   - Once confounding is confirmed, adjust via a linear mixed-effects or stratified model and optionally re-run `Q_Shift` on the doubly residualized variables (`cross_fit_double_residualize`) to check for nested confounding (such as `sex` within penguin species).

---

## Interactive Single-File Web Demo ([Live Demo](https://samwalrus.github.io/simpson-emm/))

Visit **[https://samwalrus.github.io/simpson-emm/](https://samwalrus.github.io/simpson-emm/)** or open [`docs/index.html`](docs/index.html) locally in any modern browser (no server, build step, or internet connection needed):
- **Tab 1 — Live Diagnostic Playground:** Run `simpson-emm` live in-browser with selectable **Max Features / Rule (1–5)** on Palmer Penguins (with one-click `species` hiding), Fisher's Iris, Statlog Heart, an interactive synthetic paradox slider lab (including 2- and 3-feature conjunctions), or **your own uploaded CSV file** (100% local in your browser). Click any rule row to inspect $`(S, \neg S)`$ trend lines and the exact Proposition 1 decomposition bar.
- **Tab 2 — Paper Benchmarks:** Interactive exploration of all 13 synthetic regimes, the composite-null residual-only vs. exposure-only vs. IUT ablation, the 3-group ρ-sweep, and the 95 → 7,850 partition scaling curve.
- **Tab 3 — Real-World Suite & Guide:** Interactive 6-dataset dashboard (`w_B` vs. `Q_Shift`) and the Good–Mittal taxonomy reference.

---

## Reproducing the Paper & Running Tests

```bash
# Run unit & mathematical property tests (Proposition 1, Corollary 1, scale invariance, IUT composite nulls)
pytest -q

# Optional: download the two larger public datasets (Adult Income & UCI Diabetes 130-US EHR)
python data/fetch_real_data.py
python data/fetch_ehr_data.py

# Re-run the full synthetic + real-world benchmark suite (~6-7 min)
python simulations/run_simpson_diagnostic.py

# Regenerate all paper figures into outputs/
python simulations/plot_paper1_figures.py
```

---

## Repository Layout

```text
simpson-emm/
├── docs/
│   └── index.html                       # Self-contained interactive demo & results explorer (GitHub Pages)
├── pyproject.toml                       # Package & `simpson-emm` CLI definition
├── src/simpson_emm/
│   ├── simpson_emm.py                   # Core 6-matvec Q_Rev / Q_Shift engine, IUT calibration & API
│   ├── candidates.py                    # Depth-1 & depth-2 symbolic candidate pool generator
│   ├── mixed_nuisance.py                # Cross-fitted REML double residualization for post-adjustment audits
│   └── cli.py                           # `simpson-emm` command-line tool
├── simulations/
│   ├── run_simpson_diagnostic.py        # Full 13-regime synthetic + 6-dataset real-world benchmark
│   └── plot_paper1_figures.py           # Generates paper figures in outputs/
├── tests/
│   └── test_simpson_diagnostic.py       # Unit & property tests
├── data/                                # Included CSVs (Penguins, Pima, Heart) + fetch scripts
├── outputs/                             # Saved benchmark JSON & publication figures
└── paper/                               # Manuscript LaTeX source (`main.tex`), `references.bib`, and `main.pdf`
```

---

## Citation

If you use `simpson-emm`, please cite:

```bibtex
@misc{neaves2026simpsonemm,
  title  = {When the Whole Disagrees with Its Parts: Exceptional Model Mining as a Diagnostic for {S}impson's Paradox},
  author = {Neaves, Samuel R.},
  year   = {2026},
  url    = {https://github.com/samwalrus/simpson-emm}
}
```
