"""Unified symbolic & K-way partition candidate generator for simpson-emm.

Supports:
  1. Native K-way categorical partitions (e.g., 3 species, 12 sites, 18 hospital specialties)
     so multi-level confounders are never dropped by a binary support threshold.
  2. Depth-1 atomic binary splits over categorical levels and quantile-binned numeric features.
  3. Depth-d (d >= 2) conjunctive rules r = (p_1 ∧ ... ∧ p_d) represented by their exact
     2^d-cell predicate cross-classification rather than binary (S, not S), eliminating
     rule-induced Berkson collider bias under crossed nulls.
  4. Deterministic stable tie-breaking and canonical partition deduplication that records
     all equivalent descriptions for each unique partition.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List, Literal, Optional, Sequence, Tuple
import numpy as np
import pandas as pd

PartitionKind = Literal["kway_categorical", "binary", "cross_classified"]


@dataclass(frozen=True)
class DiagnosticConfig:
    """Single shared search & calibration configuration across Python API, CLI, and Web UI."""

    max_depth: int = 2
    min_support: float = 0.08
    min_stratum_n: int = 10
    min_covered_frac: float = 0.85
    categorical_max_unique: int = 8
    max_k_strata: int = 30
    quantiles: Tuple[float, ...] = (0.33, 0.50, 0.67)
    max_candidates: Optional[int] = 10000
    include_kway_categorical: bool = True
    include_binary_splits: bool = True
    n_bootstrap: int = 499
    alpha: float = 0.05
    seed: int = 42

    @property
    def max_support(self) -> float:
        return 1.0 - self.min_support

    def to_dict(self) -> Dict:
        d = asdict(self)
        d["max_support"] = round(self.max_support, 4)
        return d


@dataclass(frozen=True)
class PartitionRule:
    """Metadata for a single canonical candidate partition."""

    rule_id: str
    predicates: Tuple[str, ...]
    columns: Tuple[str, ...]
    kind: PartitionKind
    depth: int
    n_strata: int
    primary_support: float
    equivalent_rules: Tuple[str, ...] = ()

    def __len__(self) -> int:
        return len(self.predicates)


@dataclass
class PartitionPool:
    """Canonical collection of candidate K-way and cross-classified partitions."""

    rules: List[PartitionRule]
    strata_codes: np.ndarray   # shape (M, n), dtype int16, canonical labels 0..K-1
    primary_masks: np.ndarray  # shape (M, n), dtype uint8, 1 where named subgroup holds
    config: DiagnosticConfig
    capped: bool = False

    def __len__(self) -> int:
        return len(self.rules)


def canonicalize_partition(codes: np.ndarray) -> Tuple[np.ndarray, bytes]:
    """Relabel stratum integers canonically in order of first row appearance (0..K-1)."""
    codes = np.asarray(codes, dtype=np.int32).ravel()
    _, first_idx, inv = np.unique(codes, return_index=True, return_inverse=True)
    order = np.argsort(first_idx, kind="mergesort")
    remap = np.empty(len(order), dtype=np.int16)
    remap[order] = np.arange(len(order), dtype=np.int16)
    canon = remap[inv]
    return canon, canon.tobytes()


def is_categorical_series(series: pd.Series, max_unique_numeric: int = 8) -> bool:
    """Consistent categorical vs continuous detection shared across Python and JS."""
    if (
        isinstance(series.dtype, pd.CategoricalDtype)
        or pd.api.types.is_object_dtype(series)
        or pd.api.types.is_string_dtype(series)
        or series.dtype == bool
    ):
        return True
    non_null = series.dropna()
    return len(pd.unique(non_null)) <= max_unique_numeric


def _kind_priority(kind: PartitionKind) -> int:
    return {"kway_categorical": 0, "binary": 1, "cross_classified": 2}[kind]


def build_partition_pool(
    df: pd.DataFrame,
    feature_cols: Sequence[str],
    config: Optional[DiagnosticConfig] = None,
    *,
    max_depth: Optional[int] = None,
    min_support: Optional[float] = None,
    max_candidates: Optional[int] = None,
) -> PartitionPool:
    """Build canonical K-way categorical, binary atomic, and cross-classified conjunctive partitions."""
    cfg = config or DiagnosticConfig()
    if max_depth is not None or min_support is not None or max_candidates is not None:
        cfg = DiagnosticConfig(
            max_depth=cfg.max_depth if max_depth is None else max_depth,
            min_support=cfg.min_support if min_support is None else min_support,
            min_stratum_n=cfg.min_stratum_n,
            min_covered_frac=cfg.min_covered_frac,
            categorical_max_unique=cfg.categorical_max_unique,
            max_k_strata=cfg.max_k_strata,
            quantiles=cfg.quantiles,
            max_candidates=cfg.max_candidates if max_candidates is None else max_candidates,
            include_kway_categorical=cfg.include_kway_categorical,
            include_binary_splits=cfg.include_binary_splits,
            n_bootstrap=cfg.n_bootstrap,
            alpha=cfg.alpha,
            seed=cfg.seed,
        )
    if cfg.max_depth < 1:
        raise ValueError(f"max_depth must be >= 1, got {cfg.max_depth}")

    n = len(df)
    if n == 0 or not feature_cols:
        return PartitionPool([], np.zeros((0, n), dtype=np.int16), np.zeros((0, n), dtype=np.uint8), cfg)

    min_n = max(cfg.min_stratum_n, int(np.floor(n * cfg.min_support)))
    max_n = n - min_n

    # Collect raw entries: (sort_key, rule_id, preds, cols, kind, depth, codes, primary_mask, primary_sup)
    raw_entries: List[Tuple] = []
    # Atomic binary predicates used to build depth >= 2 predicate cross-classifications
    atomics: List[Tuple[str, str, np.ndarray, float]] = []

    for col in feature_cols:
        series = df[col]
        vals = series.to_numpy()
        non_null = pd.unique(series.dropna())
        if len(non_null) < 2:
            continue

        is_cat = is_categorical_series(series, cfg.categorical_max_unique)
        is_binary_num = (
            series.dtype == bool
            or (
                pd.api.types.is_numeric_dtype(series)
                and set(np.unique(vals[~pd.isna(vals)])).issubset({0, 1})
            )
        )

        # 1. Native K-way categorical partition (captures K=3..30 groups regardless of 10% binary support!)
        if cfg.include_kway_categorical and is_cat and len(non_null) >= 3 and len(non_null) <= cfg.max_k_strata:
            cat_vals = pd.Categorical(series.astype(str))
            codes_raw = cat_vals.codes.astype(np.int16)
            uniq, cnts = np.unique(codes_raw, return_counts=True)
            valid_mask = cnts >= cfg.min_stratum_n
            if int(np.sum(valid_mask)) >= 2 and float(np.sum(cnts[valid_mask])) / n >= cfg.min_covered_frac:
                k_total = len(uniq)
                rid = f"{col} [{k_total}-way]"
                pm = (codes_raw == uniq[int(np.argmax(cnts))]).astype(np.uint8)
                sup_min = float(np.min(cnts[valid_mask])) / n
                raw_entries.append((
                    (1, _kind_priority("kway_categorical"), -sup_min, rid),
                    rid, (rid,), (col,), "kway_categorical", 1, codes_raw, pm, float(pm.mean())
                ))

        # 2. Atomic binary predicates
        if is_binary_num:
            m1 = (vals == 1).astype(np.uint8)
            c1 = int(m1.sum())
            if min_n <= c1 <= max_n:
                for pred_lbl, mask_b, cnt_b in [(f"{col}=1", m1, c1), (f"{col}=0", 1 - m1, n - c1)]:
                    sup = cnt_b / n
                    atomics.append((pred_lbl, col, mask_b, sup))
                    if cfg.include_binary_splits:
                        bal = min(sup, 1.0 - sup)
                        raw_entries.append((
                            (1, 1, -bal, pred_lbl),
                            pred_lbl, (pred_lbl,), (col,), "binary", 1, mask_b.astype(np.int16), mask_b, sup
                        ))
        elif is_cat:
            for v in sorted(non_null, key=str):
                m_v = (vals == v).astype(np.uint8)
                c_v = int(m_v.sum())
                if min_n <= c_v <= max_n:
                    sup = c_v / n
                    pred_lbl = f"{col}={v}"
                    atomics.append((pred_lbl, col, m_v, sup))
                    if cfg.include_binary_splits:
                        bal = min(sup, 1.0 - sup)
                        raw_entries.append((
                            (1, 1, -bal, pred_lbl),
                            pred_lbl, (pred_lbl,), (col,), "binary", 1, m_v.astype(np.int16), m_v, sup
                        ))
        else:
            fvals = vals.astype(np.float64)
            qs = np.unique(np.quantile(fvals, cfg.quantiles))
            seen_q = set()
            for q in qs:
                q_str = f"{q:.2f}"
                if q_str in seen_q:
                    continue
                seen_q.add(q_str)
                m_gt = (fvals > q).astype(np.uint8)
                c_gt = int(m_gt.sum())
                if min_n <= c_gt <= max_n:
                    for pred_lbl, mask_b, cnt_b in [(f"{col}>{q_str}", m_gt, c_gt), (f"{col}<={q_str}", 1 - m_gt, n - c_gt)]:
                        sup = cnt_b / n
                        atomics.append((pred_lbl, col, mask_b, sup))
                        if cfg.include_binary_splits:
                            bal = min(sup, 1.0 - sup)
                            raw_entries.append((
                                (1, 2, -bal, pred_lbl),
                                pred_lbl, (pred_lbl,), (col,), "binary", 1, mask_b.astype(np.int16), mask_b, sup
                            ))

    # 3. Depth >= 2 cross-classified predicate rules (2^d cells, eliminating binary ¬S collider bias!)
    capped = False
    if cfg.max_depth >= 2 and len(atomics) >= 2:
        # Deduplicate atomic binary masks so a binary col's '=1' and '=0' don't double-build identical 2^d cross-grids
        uniq_atomics: List[Tuple[str, str, np.ndarray, float]] = []
        seen_atom_part = set()
        # Sort atomics deterministically so '=1' / '>' / smaller support is canonical
        for pred_lbl, col, mask_b, sup in sorted(atomics, key=lambda t: (t[1], min(t[3], 1 - t[3]), t[0])):
            _, pkey = canonicalize_partition(mask_b)
            if pkey in seen_atom_part:
                continue
            seen_atom_part.add(pkey)
            uniq_atomics.append((pred_lbl, col, mask_b, sup))

        num_a = len(uniq_atomics)
        # prev_level items: (last_idx, preds, cols, codes, conj_mask)
        prev_level = [
            (i, (uniq_atomics[i][0],), (uniq_atomics[i][1],), uniq_atomics[i][2].astype(np.int16), uniq_atomics[i][2])
            for i in range(num_a)
        ]
        seen_cross_keys = set()
        for depth in range(2, cfg.max_depth + 1):
            if capped or not prev_level:
                break
            next_level = []
            shift = depth - 1
            for last_idx, p_preds, p_cols, p_codes, p_conj in prev_level:
                col_set = set(p_cols)
                for j in range(last_idx + 1, num_a):
                    a_pred, a_col, a_mask, _ = uniq_atomics[j]
                    if a_col in col_set:
                        continue
                    new_codes = p_codes + (a_mask.astype(np.int16) << shift)
                    new_conj = p_conj & a_mask
                    uniq_c, cnts_c = np.unique(new_codes, return_counts=True)
                    valid_c = cnts_c >= cfg.min_stratum_n
                    if int(np.sum(valid_c)) < 2:
                        continue
                    if float(np.sum(cnts_c[valid_c])) / n < cfg.min_covered_frac:
                        continue
                    # Require at least one cell of the target conjunction to be non-trivial (or min cell >= min_stratum_n)
                    # Note: for cross-classification we still pick the most informative named corner if conj is small
                    conj_cnt = int(new_conj.sum())
                    if conj_cnt < cfg.min_stratum_n:
                        # Pick the largest non-zero corner as primary display mask
                        best_c = uniq_c[int(np.argmax(cnts_c))]
                        disp_mask = (new_codes == best_c).astype(np.uint8)
                    else:
                        disp_mask = new_conj
                    canon_c, ckey = canonicalize_partition(new_codes)
                    if ckey in seen_cross_keys:
                        continue
                    seen_cross_keys.add(ckey)
                    preds = p_preds + (a_pred,)
                    cols = p_cols + (a_col,)
                    rid = " × ".join(preds)
                    sup_disp = float(disp_mask.mean())
                    bal = min(sup_disp, 1.0 - sup_disp)
                    raw_entries.append((
                        (depth, 3, -bal, rid),
                        rid, preds, cols, "cross_classified", depth, canon_c, disp_mask, sup_disp
                    ))
                    next_level.append((j, preds, cols, new_codes, new_conj))
                    if cfg.max_candidates is not None and len(raw_entries) >= cfg.max_candidates:
                        capped = True
                        break
                if capped:
                    break
            prev_level = next_level

    # 4. Deterministic stable sort & canonical partition deduplication (collecting ALL equivalent descriptions!)
    raw_entries.sort(key=lambda e: e[0])
    canon_to_idx: Dict[bytes, int] = {}
    equiv_lists: List[List[str]] = []
    kept_meta: List[Tuple] = []
    kept_codes: List[np.ndarray] = []
    kept_masks: List[np.ndarray] = []

    for entry in raw_entries:
        _, rid, preds, cols, kind, depth, codes, pm, psup = entry
        canon_c, ckey = canonicalize_partition(codes)
        if ckey in canon_to_idx:
            idx = canon_to_idx[ckey]
            if rid not in equiv_lists[idx]:
                equiv_lists[idx].append(rid)
            continue
        canon_to_idx[ckey] = len(kept_meta)
        equiv_lists.append([rid])
        k_strata = int(canon_c.max()) + 1
        kept_meta.append((rid, preds, cols, kind, depth, k_strata, psup))
        kept_codes.append(canon_c)
        kept_masks.append(pm)

    rules = [
        PartitionRule(
            rule_id=m[0],
            predicates=m[1],
            columns=m[2],
            kind=m[3],
            depth=m[4],
            n_strata=m[5],
            primary_support=m[6],
            equivalent_rules=tuple(eq),
        )
        for m, eq in zip(kept_meta, equiv_lists)
    ]

    if not kept_codes:
        return PartitionPool([], np.zeros((0, n), dtype=np.int16), np.zeros((0, n), dtype=np.uint8), cfg, capped)

    return PartitionPool(
        rules=rules,
        strata_codes=np.vstack(kept_codes),
        primary_masks=np.vstack(kept_masks),
        config=cfg,
        capped=capped,
    )


def build_column_stratified_pool(
    df: pd.DataFrame,
    feature_cols: Sequence[str],
    max_depth: int = 2,
    config: Optional[DiagnosticConfig] = None,
) -> PartitionPool:
    """Baseline pool: plain stratified scan over single columns and full column pairs (c1 × c2).

    Continuous columns are discretized into tertiles (3 bins); categorical columns use all levels.
    """
    cfg = config or DiagnosticConfig(max_depth=max_depth)
    n = len(df)
    coded: Dict[str, Tuple[np.ndarray, int]] = {}
    for col in feature_cols:
        s = df[col]
        if s.nunique(dropna=True) < 2:
            continue
        if is_categorical_series(s, cfg.categorical_max_unique):
            if s.nunique(dropna=True) > cfg.max_k_strata:
                continue
            c = pd.Categorical(s.astype(str)).codes.astype(np.int16)
            coded[col] = (c, int(c.max()) + 1)
        else:
            try:
                c = pd.qcut(s.astype(float), q=3, labels=False, duplicates="drop").to_numpy(dtype=np.int16)
                if int(c.max()) + 1 >= 2:
                    coded[col] = (c, int(c.max()) + 1)
            except ValueError:
                continue

    cols_ok = list(coded.keys())
    raw = []
    for col in cols_ok:
        c, k = coded[col]
        uniq, cnts = np.unique(c, return_counts=True)
        valid = cnts >= cfg.min_stratum_n
        if int(np.sum(valid)) >= 2 and float(np.sum(cnts[valid])) / n >= cfg.min_covered_frac:
            rid = f"{col} [{k}-way]"
            pm = (c == uniq[int(np.argmax(cnts))]).astype(np.uint8)
            raw.append(((1, rid), rid, (col,), (col,), "kway_categorical", 1, c, pm, float(pm.mean())))

    if max_depth >= 2:
        for i in range(len(cols_ok)):
            for j in range(i + 1, len(cols_ok)):
                c1, k1 = coded[cols_ok[i]]
                c2, k2 = coded[cols_ok[j]]
                if k1 * k2 > cfg.max_k_strata:
                    continue
                comb = (c1 * k2 + c2).astype(np.int16)
                uniq, cnts = np.unique(comb, return_counts=True)
                valid = cnts >= cfg.min_stratum_n
                if int(np.sum(valid)) >= 2 and float(np.sum(cnts[valid])) / n >= cfg.min_covered_frac:
                    rid = f"{cols_ok[i]} × {cols_ok[j]}"
                    pm = (comb == uniq[int(np.argmax(cnts))]).astype(np.uint8)
                    raw.append(((2, rid), rid, (cols_ok[i], cols_ok[j]), (cols_ok[i], cols_ok[j]), "cross_classified", 2, comb, pm, float(pm.mean())))

    raw.sort(key=lambda e: e[0])
    seen: Dict[bytes, int] = {}
    rules: List[PartitionRule] = []
    codes_list: List[np.ndarray] = []
    masks_list: List[np.ndarray] = []
    eqs: List[List[str]] = []
    for _, rid, preds, cols, kind, depth, c, pm, psup in raw:
        canon_c, key = canonicalize_partition(c)
        if key in seen:
            eqs[seen[key]].append(rid)
            continue
        seen[key] = len(rules)
        eqs.append([rid])
        rules.append(PartitionRule(rid, preds, cols, kind, depth, int(canon_c.max()) + 1, psup))
        codes_list.append(canon_c)
        masks_list.append(pm)
    rules = [
        PartitionRule(r.rule_id, r.predicates, r.columns, r.kind, r.depth, r.n_strata, r.primary_support, tuple(eq))
        for r, eq in zip(rules, eqs)
    ]
    if not codes_list:
        return PartitionPool([], np.zeros((0, n), dtype=np.int16), np.zeros((0, n), dtype=np.uint8), cfg)
    return PartitionPool(rules, np.vstack(codes_list), np.vstack(masks_list), cfg)
