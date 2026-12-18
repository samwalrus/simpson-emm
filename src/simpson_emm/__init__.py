"""simpson_emm: Exceptional Model Mining as a Diagnostic for Simpson's & Amalgamation Paradoxes."""

from .candidates import (
    DiagnosticConfig,
    PartitionPool,
    PartitionRule,
    build_column_stratified_pool,
    build_partition_pool,
    canonicalize_partition,
)
from .reml import CrossFitREMLResult, cross_fit_double_residualize
from .simpson_emm import (
    CalibrationSummary,
    PartitionDiagnosticRecord,
    diagnose_simpson_emm,
    evaluate_cooks_emm,
    evaluate_leman_emm,
    evaluate_partition_pool,
    evaluate_stratified_column_scan,
    rank_records,
)

__all__ = [
    "CalibrationSummary",
    "CrossFitREMLResult",
    "DiagnosticConfig",
    "PartitionDiagnosticRecord",
    "PartitionPool",
    "PartitionRule",
    "build_column_stratified_pool",
    "build_partition_pool",
    "canonicalize_partition",
    "cross_fit_double_residualize",
    "diagnose_simpson_emm",
    "evaluate_cooks_emm",
    "evaluate_leman_emm",
    "evaluate_partition_pool",
    "evaluate_stratified_column_scan",
    "rank_records",
]
