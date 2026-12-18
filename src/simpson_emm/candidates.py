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
    max_candidates: Optional[int] = None,
) -> CandidatePool:
    """Build atomic (depth 1) and conjunctive (up to ``max_depth`` features) candidate subgroups.

    Supports binary (0/1 or bool), categorical/string, and continuous numeric columns.
    Uses exact level-wise Apriori support pruning and bitmask deduplication so any
    ``max_depth >= 1`` (e.g., 1, 2, 3, 4) can be searched cleanly.
    """
    if max_depth < 1:
        raise ValueError(f"max_depth must be >= 1, got {max_depth}")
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
        prev_level: List[Tuple[int, CandidateRule, np.ndarray]] = [
            (i, atomic_rules[i], atomic_masks[i]) for i in range(num_a)
        ]
        hit_cap = max_candidates is not None and len(all_rules) >= max_candidates
        for depth in range(2, max_depth + 1):
            if hit_cap or not prev_level:
                break
            next_level: List[Tuple[int, CandidateRule, np.ndarray]] = []
            for last_idx, parent_rule, parent_mask in prev_level:
                parent_cols = set(parent_rule.columns)
                parent_len = len(parent_rule.predicates)
                for j in range(last_idx + 1, num_a):
                    rj = atomic_rules[j]
                    # Do not conjoin two predicates from the same column
                    if rj.columns[0] in parent_cols:
                        continue
                    m_new = parent_mask * atomic_masks[j]
                    sup = float(np.mean(m_new))
                    if sup < min_support or sup > max_support:
                        continue
                    key = m_new.tobytes()
                    if key in seen_masks:
                        continue
                    seen_masks.add(key)
                    preds = parent_rule.predicates + rj.predicates
                    cols = parent_rule.columns + rj.columns
                    new_rule = CandidateRule(
                        rule_id=" ∧ ".join(preds),
                        predicates=preds,
                        columns=cols,
                        cost=(parent_rule.cost * parent_len + rj.cost) / depth,
                        path_cost=(parent_rule.path_cost * parent_len + rj.path_cost) / depth,
                        causal_risk=max(parent_rule.causal_risk, rj.causal_risk),
                        is_collider=(parent_rule.is_collider or rj.is_collider),
                    )
                    all_rules.append(new_rule)
                    all_masks.append(m_new)
                    next_level.append((j, new_rule, m_new))
                    if max_candidates is not None and len(all_rules) >= max_candidates:
                        hit_cap = True
                        break
                if hit_cap:
                    break
            prev_level = next_level

    if not all_masks:
        return CandidatePool(rules=[], masks=np.zeros((0, n), dtype=np.float64))

    return CandidatePool(rules=all_rules, masks=np.vstack(all_masks))
