"""Command-line interface for simpson-emm."""

from __future__ import annotations

import argparse
import sys
import pandas as pd

from .simpson_emm import diagnose_simpson_emm


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="simpson-emm",
        description="Exceptional Model Mining diagnostic for Simpson's and amalgamation paradoxes.",
    )
    parser.add_argument("csv", help="Path to input CSV file.")
    parser.add_argument("--x", required=True, help="Numeric exposure column (X).")
    parser.add_argument("--y", required=True, help="Numeric outcome column (Y).")
    parser.add_argument("--features", nargs="+", default=None, help="Descriptor columns to search (default: all other columns).")
    parser.add_argument("--hide", nargs="+", default=[], help="Columns to exclude (e.g., to test hidden-group reconstruction).")
    parser.add_argument("--depth", type=int, default=2, help="Max features per rule / conjunction depth (>= 1; default: 2).")
    parser.add_argument("--max-candidates", type=int, default=10000, help="Max candidate rules to evaluate (default: 10000; 0 for unlimited).")
    parser.add_argument("--min-support", type=float, default=0.08, help="Minimum subgroup support fraction (default: 0.08).")
    parser.add_argument("--perms", type=int, default=199, help="Permutations per IUT branch (default: 199).")
    parser.add_argument("--top-k", type=int, default=5, help="Number of top partitions to display (default: 5).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
    args = parser.parse_args(argv)

    df = pd.read_csv(args.csv)
    cols = args.features if args.features is not None else [c for c in df.columns if c not in (args.x, args.y)]
    cols = [c for c in cols if c not in set(args.hide)]

    res = diagnose_simpson_emm(
        df=df,
        x_col=args.x,
        y_col=args.y,
        feature_cols=cols,
        max_depth=args.depth,
        min_support=args.min_support,
        n_permutations=args.perms,
        top_k=args.top_k,
        seed=args.seed,
        max_candidates=None if args.max_candidates <= 0 else args.max_candidates,
    )

    print(f"Dataset: {args.csv} (n={res['n']}, depth<={args.depth}, partitions={res['n_partitions_tested']})")
    print(f"Target:  {args.y} ~ {args.x}   |   Pooled OLS slope beta_D = {res['beta_global']:+.4f}")
    print(f"Status:  {res['status']}")
    cr, cs = res["cal_q_rev"], res["cal_q_shift"]
    print(f"Q_Rev   IUT p_amalg = {cr.p_value:.4f} (p_resid={cr.p_resid:.4f}, p_exp={cr.p_exp:.4f}, max OLS z={cr.observed_max:.2f})")
    print(f"Q_Shift IUT p_amalg = {cs.p_value:.4f} (p_resid={cs.p_resid:.4f}, p_exp={cs.p_exp:.4f}, max OLS z={cs.observed_max:.2f})")

    def _print_table(title: str, recs):
        print(f"\n{title}")
        print(f"{'Rank':>4}  {'Rule':42s} {'Sup':>5} {'beta_S':>8} {'beta_~S':>8} {'w_B':>5} {'|dBeta|':>8} {'Q_Rev':>6} {'Q_Shft':>6}")
        for i, r in enumerate(recs, 1):
            db = abs(r.beta_within - r.beta_global)
            print(
                f"{i:>4}  {r.rule.rule_id[:42]:42s} {r.support:5.2f} {r.beta_sub:+8.4f} {r.beta_comp:+8.4f} "
                f"{r.w_between:5.2f} {db:8.4f} {r.q_rev:6.2f} {r.q_shift:6.2f}"
            )

    _print_table("Top partitions by Q_Shift (General Amalgamation Paradox):", res["top_q_shift"])
    if res["top_q_rev"] and res["top_q_rev"][0].q_rev > 0:
        _print_table("Top partitions by Q_Rev (Classical Sign Reversal):", res["top_q_rev"])
    print("\nNote: Always verify practical magnitude (w_B, |dBeta|) and causal role (confounder vs. collider) before adjusting.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
