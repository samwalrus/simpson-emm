# `simpson-emm`

**When the Whole Disagrees with Its Parts: Exceptional Model Mining as a Diagnostic for Simpson's Paradox**

`simpson-emm` is a lightweight Python package, CLI, and single-file interactive web app that uses **Exceptional Model Mining (EMM)** to alert analysts when an aggregate linear regression slope $`Y \sim X`$ may be distorted — exaggerated, masked, or reversed in sign — by **Simpson's Paradox** or the broader **Good–Mittal amalgamation paradox** (Good & Mittal, 1987), even when the responsible grouping structure is multi-level ($`K \le 30`$), hidden behind proxies, or requires a symbolic conjunction of attributes ($`a_1 \times a_2 \times \dots \times a_d`$).

- **Live Interactive Web Demo & Results Explorer:** **[Try it in your browser → https://samwalrus.github.io/simpson-emm/](https://samwalrus.github.io/simpson-emm/)** (or open [`docs/index.html`](docs/index.html) locally — 100% client-side, zero server required).
- **Paper PDF:** [`paper/main.pdf`](paper/main.pdf) (source in [`paper/main.tex`](paper/main.tex)).

---

## Why `simpson-emm`?

When you fit a pooled linear regression $`Y \sim X`$ across a dataset, an unmodeled grouping variable $`P = \{C_1, \dots, C_K\}`$ decomposes the pooled OLS slope identically via Robinson's (1950) within/between identity, $`\hat{\beta}_D = (1 - w_B)\hat{\beta}_{\mathrm{within}}(P) + w_B \hat{\beta}_{\mathrm{between}}(P)`$, and can pull $`\hat{\beta}_D`$ strictly outside the range of its subpopulation slopes:

| Pooled $`\beta_D`$ | Stratum 1 ($`\beta_1`$) | Stratum 2 ($`\beta_2`$) | Outside range? | Alert status | Interpretation |
|---:|---:|---:|:---:|---|---|
| `+0.8` | `-0.3` | `-0.5` | Yes | `SIMPSON_REVERSAL_ALERT` | Classical Simpson sign reversal |
| `+0.8` | `+0.1` | `+0.2` | Yes | `AMALGAMATION_ALERT` | Confounding exaggeration |
| `+0.1` | `+0.7` | `+0.9` | Yes | `AMALGAMATION_ALERT` | Suppression / masking |
| `+0.8` | `0.0` | `0.0` | Yes | `AMALGAMATION_ALERT` | Spurious pooled trend (zero within groups) |
| `+0.8` | `+0.2` | `+1.4` | **No** | **`NO_ALERT`** | Ordinary effect modification (heterogeneity) |

`simpson-emm` shares one documented configuration (`DiagnosticConfig`) identically across its Python API, CLI, and browser engine:
- **Native $`K`$-way categorical partitions ($`K \le 30`$)** — captures multi-level confounders (such as 12 clinics or 18 admitting medical specialties) that binary support thresholds otherwise drop.
- **Atomic binary splits & full $`2^d`$ symbolic cross-classifications** (arbitrary `max_depth`, default `2`) — evaluates depth-$`d`$ conjunctions via their full $`2^d`$-cell cross-classification rather than binary $`(S, \neg S)`$, eliminating rule-induced Berkson collider bias under crossed exposure-and-intercept nulls, with deterministic stable tie-breaking and full `equivalent_rules` grouping.
- **Exact paired Wald distortion statistic (`Q_Shift`) & 95% CI** — computes the exact heteroscedasticity-robust paired influence-function sandwich standard error for $`\hat{\Delta}(P) = \hat{\beta}_{\mathrm{within}}(P) - \hat{\beta}_D`$, yielding a proper Wald statistic $`Q_{\mathrm{Shift}}(P) = |\hat{\Delta}(P)| / \widehat{\mathrm{SE}}(\hat{\Delta}(P))`$ and 95% shift confidence interval.
- **Simultaneous Rademacher multiplier bootstrap (`p_amalg`)** — calibrates the exact reported $`\max_P Q_{\mathrm{Shift}}(P)`$ across all $`M`$ partitions in one matrix multiplication, controlling false alarms at 0.0%–0.6% across linear nulls, pure intercept shifts, pure exposure shifts, crossed nulls, ordinary effect modification, and large search spaces.
- **Separate multiplicity-adjusted Sign Reversal Confirmation (`Q_Rev`, `p_rev_confirm`)** — separates confirmed sign reversals (`SIMPSON_REVERSAL_ALERT`, requiring significant $`\hat{\beta}_D`$, calibrated distortion, multiplicity-adjusted opposite within-slope, and every supported stratum opposing $`\mathrm{sign}(\hat{\beta}_D)`$) from non-reversing shifts and zero-within-slope spurious trends (`AMALGAMATION_ALERT`).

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
  --boot 499
```

Example output:

```text
Dataset: data/penguins.csv (n=333/344 rows used, 47 canonical partitions)
Config:  depth<=2, support=[0.08, 0.92], min_stratum_n=10, quantiles=(0.33, 0.5, 0.67), B=499, alpha=0.05
Target:  bill_depth_mm ~ bill_length_mm   |   Pooled OLS beta_D = -0.0823 (HC3 SE=0.0180, p=0.0000)
Status:  SIMPSON_REVERSAL_ALERT
Amalgamation distortion: max Q_Shift = 10.78, p_amalg <= 0.0020 (null q95=3.01)
Sign reversal confirm:   max Q_Rev   = 2.05, p_rev_confirm = 0.0201 (Bonferroni z_thr=3.07)
WARNING: Dropped 11 of 344 rows with missing values ({'bill_length_mm': 2, 'bill_depth_mm': 2, 'flipper_length_mm': 2, 'body_mass_g': 2, 'sex': 11}).

Top partitions by Q_Shift (Good-Mittal Amalgamation Paradox):
  [1] flipper_length_mm<=209.44 × island=Torgersen  (cross_classified, K=3)
      beta_within=+0.0699  shift=+0.1522 95% CI [+0.1246, +0.1799] (185% of |beta_D|)  w_B=0.32  Q_Shift=10.78  Q_Rev=1.38
      Stratum slopes range: [+0.0360, +0.2358] (pooled=-0.0823)
  [2] body_mass_g<=4050.00 × flipper_length_mm<=209.44  (cross_classified, K=3)
      beta_within=+0.0568  shift=+0.1391 95% CI [+0.1126, +0.1656] (169% of |beta_D|)  w_B=0.28  Q_Shift=10.29  Q_Rev=0.00
      Stratum slopes range: [-0.0882, +0.2317] (pooled=-0.0823)
  [3] body_mass_g<=4561.00 × flipper_length_mm<=209.44  (cross_classified, K=4)
      beta_within=+0.0609  shift=+0.1432 95% CI [+0.1156, +0.1708] (174% of |beta_D|)  w_B=0.27  Q_Shift=10.18  Q_Rev=0.00
      Stratum slopes range: [-0.4793, +0.6447] (pooled=-0.0823)
  [4] flipper_length_mm<=209.44  (binary, K=2)
      Equivalent partitions: flipper_length_mm>209.44
      beta_within=+0.0539  shift=+0.1362 95% CI [+0.1091, +0.1634] (165% of |beta_D|)  w_B=0.26  Q_Shift=9.83  Q_Rev=1.57
      Stratum slopes range: [+0.0267, +0.2221] (pooled=-0.0823)

Top partitions by Q_Rev (Sign Reversal Confirmation):
  [1] flipper_length_mm<=197.00 × island=Torgersen  (cross_classified, K=3)
      beta_within=+0.0831  shift=+0.1654 95% CI [+0.1265, +0.2043] (201% of |beta_D|)  w_B=0.39  Q_Shift=8.34  Q_Rev=2.05
      Stratum slopes range: [+0.0458, +0.1563] (pooled=-0.0823)
```

CLI options:
- `--x`, `--y`: numeric exposure and outcome column names (required).
- `--features COL1 COL2 ...`: explicit list of descriptor columns to search (defaults to all other columns).
- `--hide COL1 ...`: columns to exclude from the search.
- `--depth INT`: maximum number of features per rule (any integer ≥ 1; default `2`).
- `--min-support FLOAT`: minimum binary split support fraction (default `0.08`, yielding `[0.08, 0.92]`).
- `--boot INT`: Rademacher multiplier bootstrap replicates for `p_amalg` (default `499`; use `999` for publication runs).
- `--max-candidates INT`: safety cap on candidate partitions for deeper searches (default `10000`; `0` for unlimited).
- `--top-k INT`: number of top partitions to display (default `5`).
- `--seed INT`: random seed (default `42`).

---

### 2. Python API

#### One-call diagnostic (`diagnose_simpson_emm`)

```python
import pandas as pd
from simpson_emm import DiagnosticConfig, diagnose_simpson_emm

df = pd.read_csv("data/penguins.csv")

cfg = DiagnosticConfig(max_depth=2, min_support=0.08, n_bootstrap=499, seed=42)
res = diagnose_simpson_emm(
    df,
    x_col="bill_length_mm",
    y_col="bill_depth_mm",
    feature_cols=["island", "sex", "flipper_length_mm", "body_mass_g"],  # species hidden
    config=cfg,
)

cal = res["calibration"]
op = "<=" if cal.p_amalg_is_floor else "="
print(res["status"], f"beta_D={cal.beta_global:+.4f}", f"p_amalg {op} {cal.p_amalg:.4f}", f"p_rev={cal.p_rev_confirm:.4f}")
for w in res["warnings"]:
    print("WARNING:", w)

for r in res["top_q_shift"][:3]:
    lo, hi = r.ci95_shift
    print(
        f"{r.rule.rule_id}  (K={r.n_valid_strata})  "
        f"shift={r.slope_shift:+.4f} [{lo:+.4f}, {hi:+.4f}] ({100*r.rel_slope_shift:.0f}%)  "
        f"w_B={r.w_between:.2f}  Q_Shift={r.q_shift:.2f}  Q_Rev={r.q_rev:.2f}"
    )
```

#### Lower-level API (custom pools, published baselines, & post-REML re-audits)

```python
import pandas as pd
from simpson_emm import (
    DiagnosticConfig,
    build_partition_pool,
    evaluate_partition_pool,
    evaluate_leman_emm,
    evaluate_cooks_emm,
    cross_fit_double_residualize,
)

df = pd.read_csv("data/penguins.csv").dropna().reset_index(drop=True)
x = df["bill_length_mm"].to_numpy(float)
y = df["bill_depth_mm"].to_numpy(float)

# 1. Compare published regression EMM baselines (Leman 2008, Cook's D 2012) on the same pool
cfg = DiagnosticConfig(max_depth=1, n_bootstrap=499, seed=42)
pool = build_partition_pool(df, ["species", "island", "sex", "flipper_length_mm", "body_mass_g"], config=cfg)
lem = evaluate_leman_emm(x, y, pool, n_bootstrap=499, seed=42)
cook = evaluate_cooks_emm(x, y, pool, n_permutations=99, seed=42)
print("Leman max |z|:", round(lem["max_score"], 2), "Cook max D:", round(cook["max_score"], 2))

# 2. Re-audit after 5-fold cross-fitted REML double residualization on `species` -> flags nested `sex` shift
fit = cross_fit_double_residualize(x, y, groups=df["species"].to_numpy(), n_splits=5, random_state=42)
pool_post = build_partition_pool(df, ["island", "sex", "flipper_length_mm", "body_mass_g"], config=cfg)
recs_post, cal_post = evaluate_partition_pool(fit.x_tilde, fit.y_tilde, pool_post)
top = max(recs_post, key=lambda r: r.q_shift)
print("Post-REML top nested rule:", top.rule.rule_id, f"Q_Shift={top.q_shift:.2f}", f"shift={top.slope_shift:+.4f}")
```

---

## How to Interpret Diagnostic Results

An alert from `simpson-emm` is an **exploratory diagnostic**, not an automatic instruction to condition on the flagged partition. Follow four checks:

1. **Read statistical calibration together with practical distortion:**
   - Check $`p_{\mathrm{amalg}} \le 0.05`$ (and $`p_{\mathrm{rev}} \le 0.05`$ for confirmed sign reversals).
   - Inspect the slope shift $`\hat{\Delta}(P) = \hat{\beta}_{\mathrm{within}}(P) - \hat{\beta}_D`$, its 95% confidence interval, and relative distortion $`|\hat{\Delta}(P)| / |\hat{\beta}_D|`$, alongside the between-stratum exposure-variance share $`w_B`$. On large datasets, minor shifts (e.g., cleaned Pima Diabetes: 19% shift; Adult Income: 13% shift) can reach $`p_{\mathrm{amalg}} \le 0.001`$, whereas Palmer Penguins (419%), Fisher's Iris (653%), Statlog Heart (54%), and 18-specialty Diabetes EHR (51%) reflect large substantive shifts.
2. **Check functional form on binary or bounded outcomes:**
   - Linear OLS slopes fitted to a curved binary logistic outcome can generate non-reversing slope shifts when $`X`$ correlates strongly with an unconfounded covariate. When `simpson-emm` displays a binary-outcome warning, verify the conditional effect with logistic regression.
3. **Verify the causal role before conditioning:**
   - Statistical slope shifts cannot separate a **pre-exposure confounder** (e.g., species, clinic, baseline severity) from a **post-outcome Berkson collider** ($`X \to Z \leftarrow Y`$). **Never condition on a collider.**
4. **Fit a mixed-effects or stratified model and re-audit:**
   - Once confounding is confirmed, fit a stratified or linear mixed-effects model and optionally re-run `simpson-emm` on 5-fold cross-fitted double residuals (`cross_fit_double_residualize`) to check for nested secondary confounding (such as `sex` within penguin `species`).

---

## Interactive Single-File Web Demo ([Live Demo](https://samwalrus.github.io/simpson-emm/))

Visit **[https://samwalrus.github.io/simpson-emm/](https://samwalrus.github.io/simpson-emm/)** or open [`docs/index.html`](docs/index.html) locally in any modern browser (zero server, build step, or network requests):
- **Tab 1 — Live Diagnostic Playground:** Runs the exact v2 engine ($`K`$-way categorical + $`2^d`$ cross-classification + paired Wald `Q_Shift` + Rademacher multiplier bootstrap + separate reversal confirmation) inside an inline **Web Worker** with live progress and Cancel. Includes RFC 4180 CSV upload (quoted commas, semicolon/tab auto-detection, explicit error & dropped-row reporting, binary string-Y encoding, XSS-safe rendering), selectable **Max Features / Rule (1–5)**, 499/999 bootstrap options, built-in Penguins / Iris / Heart (all 12 attributes) datasets, and a synthetic paradox slider lab (including crossed nulls, zero-within-slope spurious trends, $`K = 12`$ sites, and depth-2/3 conjunctions).
- **Tab 2 — Paper Benchmarks:** Interactive exploration of all 20 synthetic regimes (1,000 cohorts per primary regime) comparing `simpson-emm` against Leman (2008), Cook's D (2012), and the calibrated $`K`$-way column-pair scan, plus the $`M = 30 \to 2{,}032`$ search-space scaling curve.
- **Tab 3 — Real-World Suite & Guide:** Interactive 6-dataset uniform depth-2 dashboard ($`w_B`$ vs. relative slope distortion) and the Good–Mittal taxonomy reference.

---

## Reproducing the Paper & Running Tests

```bash
# Run unit & regression tests (Robinson identity, Corollary 1, scale invariance & HC3,
# deterministic Iris tie-breaking, crossed nulls, zero-slope, K=12, depth-3, CLI)
pytest -q

# Optional: download the two larger public datasets (Adult Income & UCI Diabetes 130-US EHR)
python data/fetch_real_data.py
python data/fetch_ehr_data.py

# Re-run the full 1,000-cohort synthetic + 6-dataset real-world benchmark suite (~15 min)
python simulations/run_simpson_diagnostic.py

# Regenerate all paper figures into outputs/
python simulations/plot_paper1_figures.py
```

---

## Repository Layout

```text
simpson-emm/
├── docs/
│   └── index.html                       # Self-contained v2 interactive demo & results explorer (GitHub Pages)
├── pyproject.toml                       # Package & `simpson-emm` CLI definition
├── src/simpson_emm/
│   ├── candidates.py                    # Shared DiagnosticConfig, K-way & 2^d cross-classified pool, tie-breaking
│   ├── simpson_emm.py                   # Paired Wald Q_Shift, multiplier bootstrap, reversal confirm & baselines
│   ├── reml.py                          # Compact 1D REML & 5-fold cross-fitted double residualization
│   └── cli.py                           # `simpson-emm` command-line tool
├── simulations/
│   ├── run_simpson_diagnostic.py        # 1,000-cohort synthetic + uniform 6-dataset real-world benchmark
│   └── plot_paper1_figures.py           # Generates v2 publication figures in outputs/
├── tests/
│   └── test_simpson_diagnostic.py       # 9 unit & regression tests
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
