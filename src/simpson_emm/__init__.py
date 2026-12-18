"""simpson_emm: Exceptional Model Mining as a Diagnostic for Simpson's and Amalgamation Paradoxes."""

from .candidates import CandidatePool, CandidateRule, build_candidate_pool
from .mixed_nuisance import cross_fit_double_residualize
from .simpson_emm import (
    SimpsonCalibrationResult,
    SimpsonPartitionRecord,
    analyze_conventional_emm_signatures,
    calibrate_simpson_emm,
    compute_simpson_scores_vectorized,
    deduplicate_complement_partitions,
    diagnose_simpson_emm,
    score_simpson_emm,
    single_column_simpson_scan,
)

__all__ = [
    "CandidatePool",
    "CandidateRule",
    "SimpsonCalibrationResult",
    "SimpsonPartitionRecord",
    "analyze_conventional_emm_signatures",
    "build_candidate_pool",
    "calibrate_simpson_emm",
    "compute_simpson_scores_vectorized",
    "cross_fit_double_residualize",
    "deduplicate_complement_partitions",
    "diagnose_simpson_emm",
    "score_simpson_emm",
    "single_column_simpson_scan",
]
