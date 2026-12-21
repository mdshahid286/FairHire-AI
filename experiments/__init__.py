"""
Experiments package containing benchmark suites and dataset-scale evaluations.
"""

from experiments.benchmark_suite import (
    compute_decision_flip_rate,
    run_mcnemar_significance,
    bootstrap_confidence_intervals,
)

__all__ = [
    "compute_decision_flip_rate",
    "run_mcnemar_significance",
    "bootstrap_confidence_intervals",
]
