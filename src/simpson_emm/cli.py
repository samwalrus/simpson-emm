"""Command-line interface for simpson-emm."""

from __future__ import annotations

import argparse
import sys
import textwrap
import pandas as pd

from .candidates import DiagnosticConfig
from .simpson_emm import diagnose_simpson_emm


def _fmt_p(p: float, is_floor: bool = False) -> str:
    return f"<= {p:.4f}" if is_floor else f"= {p:.4f}"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="simpson-emm",
        description="Calibrated Exceptional Model Mining diagnostic for Simpson's and amalgamation paradoxes.",
    )
    parser.add_argument("csv", help="Path to input CSV file.")
    parser.add_argument("--x", required=True, help="Numeric exposure column (X).")
    parser.add_argument("--y", required=True, help="Numeric outcome column (Y).")
    parser.add_argument("--features", nargs="+", default=None, help="Descriptor columns (default: all other columns).")
    parser.add_argument("--hide", nargs="+", default=[], help="Columns to exclude from the search.")
    parser.add_argument("--depth", type=int, default=2, help="Max features per rule (>= 1; default: 2).")
    parser.add_argument("--min-support", type=float, default=0.08, help="Minimum binary split support (default: 0.08).")
    parser.add_argument("--boot", type=int, default=499, help="Rademacher multiplier bootstrap replicates (default: 499).")
    parser.add_argument("--max-candidates", type=int, default=10000, help="Candidate safety cap (default: 10000; 0 for unlimited).")
    parser.add_argument("--top-k", type=int, default=5, help="Number of top partitions to display (default: 5).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
    args = parser.parse_args(argv)

    df = pd.read_csv(args.csv)
    cols = args.features if args.features is not None else [c for c in df.columns if c not in (args.x, args.y)]
    cols = [c for c in cols if c not in set(args.hide)]

    cfg = DiagnosticConfig(
        max_depth=args.depth,
        min_support=args.min_support,
        max_candidates=None if args.max_candidates <= 0 else args.max_candidates,
        n_bootstrap=args.boot,
        seed=args.seed,
    )
    res = diagnose_simpson_emm(df=df, x_col=args.x, y_col=args.y, feature_cols=cols, config=cfg, top_k=args.top_k)
    cal = res["calibration"]

    print(f"Dataset: {args.csv} (n={res['n']}/{res['n_input']} rows used, {res['n_partitions_tested']} canonical partitions)")
    print(
        f"Config:  depth<={cfg.max_depth}, support=[{cfg.min_support:.2f}, {cfg.max_support:.2f}], "
        f"min_stratum_n={cfg.min_stratum_n}, quantiles={cfg.quantiles}, B={cfg.n_bootstrap}, alpha={cfg.alpha}"
    )
    print(
        f"Target:  {args.y} ~ {args.x}   |   Pooled OLS beta_D = {cal.beta_global:+.4f} "
        f"(HC3 SE={cal.se_global_hc3:.4f}, p={cal.p_global:.4f})"
    )
    print(f"Status:  {res['status']}")
    print(
        f"Amalgamation distortion: max Q_Shift = {cal.observed_max_shift:.2f}, "
        f"p_amalg {_fmt_p(cal.p_amalg, cal.p_amalg_is_floor)} (null q95={cal.null_q95:.2f})"
    )
    print(
        f"Sign reversal confirm:   max Q_Rev   = {cal.observed_max_rev:.2f}, "
        f"p_rev_confirm = {cal.p_rev_confirm:.4f} (Bonferroni z_thr={cal.z_rev_threshold:.2f})"
    )

    for w in res["warnings"]:
        print(f"WARNING: {w}")

    def _print_table(title: str, recs):
        print(f"\n{title}")
        for i, r in enumerate(recs, 1):
            wrapped = textwrap.wrap(r.rule.rule_id, width=74) or [r.rule.rule_id]
            print(f"  [{i}] {wrapped[0]}  ({r.rule.kind}, K={r.n_valid_strata})")
            for line in wrapped[1:]:
                print(f"      {line}")
            if len(r.rule.equivalent_rules) > 1:
                others = ", ".join(r.rule.equivalent_rules[1:4])
                print(f"      Equivalent partitions: {others}")
            print(
                f"      beta_within={r.beta_within:+.4f}  shift={r.slope_shift:+.4f} "
                f"95% CI [{r.ci95_shift[0]:+.4f}, {r.ci95_shift[1]:+.4f}] ({100*r.rel_slope_shift:.0f}% of |beta_D|)  "
                f"w_B={r.w_between:.2f}  Q_Shift={r.q_shift:.2f}  Q_Rev={r.q_rev:.2f}"
            )
            print(
                f"      Stratum slopes range: [{r.min_stratum_slope:+.4f}, {r.max_stratum_slope:+.4f}] "
                f"(pooled={r.beta_global:+.4f})"
            )

    _print_table("Top partitions by Q_Shift (Good-Mittal Amalgamation Paradox):", res["top_q_shift"])
    if res["top_q_rev"] and res["top_q_rev"][0].q_rev > 0:
        _print_table("Top partitions by Q_Rev (Sign Reversal Confirmation):", res["top_q_rev"])
    print("\nNote: Verify practical magnitude (slope shift CI), functional form, and causal role (confounder vs. collider) before adjusting.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
