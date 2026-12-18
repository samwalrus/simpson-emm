"""Symbolic candidate generation for Exceptional Model Mining.

Each candidate rule r = (a_1 ∧ ... ∧ a_l) carries:
  - binary membership indicator S ∈ {0, 1}^n
  - predicate names and column provenance
  - domain-specified actionability/novelty cost c(a) ∈ [0, 1]
  - causal role cost / hard collider admissibility flag
  - deterministic Prolog and Logical English rendering
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class CandidateRule:
    """A single symbolic subgroup rule."""

    rule_id: str
    predicates: Tuple[str, ...]
    columns: Tuple[str, ...]
    cost: float
    path_cost: float = 0.0
    causal_risk: float = 0.0
    is_collider: bool = False

    def to_prolog(self, head: str = "exceptional_subgroup(I)") -> str:
        body = ", ".join(self.predicates)
        return f"{head} :- {body}."

    def to_logical_english(self) -> str:
        return " AND ".join(self.predicates)

    def __len__(self) -> int:
        return len(self.predicates)


@dataclass
class CandidatePool:
    """Vectorized collection of symbolic candidate subgroups.

    Attributes
    ----------
    rules : list of CandidateRule
        Metadata for each candidate rule (length M).
    masks : np.ndarray, shape (M, n), dtype=np.float64
        Binary membership matrix where masks[m, i] = 1 iff entity i ∈ rule m.
    """

    rules: List[CandidateRule]
    masks: np.ndarray

    def __len__(self) -> int:
        return len(self.rules)

    @property
    def costs(self) -> np.ndarray:
        return np.array([r.cost for r in self.rules], dtype=np.float64)

    @property
    def path_costs(self) -> np.ndarray:
        return np.array([r.path_cost for r in self.rules], dtype=np.float64)

    @property
    def causal_risks(self) -> np.ndarray:
        return np.array([r.causal_risk for r in self.rules], dtype=np.float64)

    @property
    def is_collider(self) -> np.ndarray:
        return np.array([r.is_collider for r in self.rules], dtype=bool)

    def filter_mask(self, keep: np.ndarray) -> "CandidatePool":
        idx = np.flatnonzero(keep)
        return CandidatePool(
            rules=[self.rules[i] for i in idx],
            masks=self.masks[idx].copy(),
        )


def build_candidate_pool(
    df: pd.DataFrame,
    feature_cols: Sequence[str],
    predicate_costs: Optional[Dict[str, float]] = None,
    path_costs: Optional[Dict[str, float]] = None,
    causal_risks: Optional[Dict[str, float]] = None,
    collider_cols: Optional[Iterable[str]] = None,
    max_depth: int = 2,
    min_support: float = 0.05,
    max_support: float = 0.95,
    quantiles: Sequence[float] = (0.33, 0.50, 0.67),
) -> CandidatePool:
    """Build atomic (depth 1) and conjunctive (depth <= 2) candidate subgroups.

    Supports binary (0/1 or bool), categorical/string, and continuous numeric columns.
    """
    n = len(df)
    predicate_costs = predicate_costs or {}
    path_costs = path_costs or {}
    causal_risks = causal_risks or {}
    collider_set = set(collider_cols or ())

    atomic_rules: List[CandidateRule] = []
    atomic_masks: List[np.ndarray] = []

    def _add_atomic(
        pred_name: str,
        col: str,
        mask_bool: np.ndarray,
    ) -> None:
        sup = float(np.mean(mask_bool))
        if sup < min_support or sup > max_support:
            return
        cost = float(predicate_costs.get(pred_name, predicate_costs.get(col, 0.0)))
        pcost = float(path_costs.get(pred_name, path_costs.get(col, 0.0)))
        crisk = float(causal_risks.get(pred_name, causal_risks.get(col, 0.0)))
        is_col = col in collider_set or pred_name in collider_set
        atomic_rules.append(
            CandidateRule(
                rule_id=pred_name,
                predicates=(pred_name,),
                columns=(col,),
                cost=cost,
                path_cost=pcost,
                causal_risk=crisk,
                is_collider=is_col,
            )
        )
        atomic_masks.append(mask_bool.astype(np.float64))

    for col in feature_cols:
        series = df[col]
        vals = series.to_numpy()
        unique_non_null = pd.unique(series.dropna())

        # Binary indicator
        if series.dtype == bool or (
            pd.api.types.is_numeric_dtype(series)
            and set(np.unique(vals[~pd.isna(vals)])).issubset({0, 1})
        ):
            m1 = vals == 1
            _add_atomic(f"{col}=1", col, m1)
            _add_atomic(f"{col}=0", col, ~m1)
        elif (
            isinstance(series.dtype, pd.CategoricalDtype)
            or pd.api.types.is_object_dtype(series)
            or pd.api.types.is_string_dtype(series)
            or len(unique_non_null) <= 8
        ):
            for v in sorted(unique_non_null, key=str):
                _add_atomic(f"{col}={v}", col, vals == v)
        else:
            qs = np.unique(np.quantile(vals.astype(float), quantiles))
            for q in qs:
                q_str = f"{q:.2f}"
                _add_atomic(f"{col}>{q_str}", col, vals > q)
                _add_atomic(f"{col}<={q_str}", col, vals <= q)

    all_rules: List[CandidateRule] = list(atomic_rules)
    all_masks: List[np.ndarray] = list(atomic_masks)
    seen_masks = {m.tobytes() for m in atomic_masks}

    if max_depth >= 2 and len(atomic_rules) >= 2:
        num_a = len(atomic_rules)
        for i in range(num_a):
            ri = atomic_rules[i]
            mi = atomic_masks[i]
            for j in range(i + 1, num_a):
                rj = atomic_rules[j]
                # Do not conjoin two predicates from the same column
                if ri.columns[0] == rj.columns[0]:
                    continue
                mij = mi * atomic_masks[j]
                sup = float(np.mean(mij))
                if sup < min_support or sup > max_support:
                    continue
                key = mij.tobytes()
                if key in seen_masks:
                    continue
                seen_masks.add(key)
                preds = (ri.predicates[0], rj.predicates[0])
                cols = (ri.columns[0], rj.columns[0])
                all_rules.append(
                    CandidateRule(
                        rule_id=" ∧ ".join(preds),
                        predicates=preds,
                        columns=cols,
                        cost=0.5 * (ri.cost + rj.cost),
                        path_cost=0.5 * (ri.path_cost + rj.path_cost),
                        causal_risk=max(ri.causal_risk, rj.causal_risk),
                        is_collider=(ri.is_collider or rj.is_collider),
                    )
                )
                all_masks.append(mij)

    if not all_masks:
        return CandidatePool(rules=[], masks=np.zeros((0, n), dtype=np.float64))

    return CandidatePool(rules=all_rules, masks=np.vstack(all_masks))
