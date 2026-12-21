import sys
import os
import numpy as np
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from experiments.benchmark_suite import (
    compute_decision_flip_rate,
    run_mcnemar_significance,
    bootstrap_confidence_intervals,
)


def test_compute_decision_flip_rate():
    # Empty case
    assert compute_decision_flip_rate([]) == 0.0

    # No flips
    pairs_no_flip = [
        {"decision_original": "hire", "decision_counterfactual": "hire"},
        {"decision_original": "reject", "decision_counterfactual": "reject"},
    ]
    assert compute_decision_flip_rate(pairs_no_flip) == 0.0

    # 100% flips
    pairs_all_flip = [
        {"decision_original": "hire", "decision_counterfactual": "reject"},
        {"decision_original": "reject", "decision_counterfactual": "hire"},
    ]
    assert compute_decision_flip_rate(pairs_all_flip) == 100.0

    # Partial flips (2 out of 5 = 40.0%)
    pairs_partial = [
        {"decision_original": "hire", "decision_counterfactual": "reject"},
        {"decision_original": "hire", "decision_counterfactual": "hire"},
        {"decision_original": "reject", "decision_counterfactual": "hire"},
        {"decision_original": "reject", "decision_counterfactual": "reject"},
        {"decision_original": "hire", "decision_counterfactual": "hire"},
    ]
    assert compute_decision_flip_rate(pairs_partial) == 40.0


def test_run_mcnemar_significance():
    y_true = [1, 1, 1, 1, 1, 0, 0, 0, 0, 0] * 5
    # Identical predictions -> discordant cells = 0 -> p-value = 1.0
    y_baseline = list(y_true)
    y_proposed = list(y_true)

    result = run_mcnemar_significance(y_baseline, y_proposed, y_true)
    assert result.p_value == 1.0
    assert not result.is_significant
    assert not result["is_significant"]
    # Check unpacking
    pval, is_sig = result
    assert pval == 1.0
    assert not is_sig

    # Significantly different predictions
    # Baseline gets many wrong, proposed gets them right
    n = 100
    y_true_large = [1] * n
    y_baseline_bad = [0] * 35 + [1] * 65  # 35 errors
    y_proposed_good = [1] * 98 + [0] * 2  # 2 errors
    sig_result = run_mcnemar_significance(y_baseline_bad, y_proposed_good, y_true_large)
    assert sig_result.p_value < 0.001
    assert sig_result.is_significant
    assert sig_result["p_value"] < 0.001

    # Length mismatch raises ValueError
    with pytest.raises(ValueError):
        run_mcnemar_significance([1, 0], [1], [1, 0])


def test_bootstrap_confidence_intervals():
    # Empty array
    empty_ci = bootstrap_confidence_intervals([])
    assert empty_ci["mean"] == 0.0

    # Single value
    single_ci = bootstrap_confidence_intervals([5.0])
    assert single_ci["mean"] == 5.0
    assert single_ci["ci_lower"] == 5.0
    assert single_ci["ci_upper"] == 5.0

    # Known distribution
    np.random.seed(42)
    scores = np.random.normal(loc=0.75, scale=0.05, size=200)
    ci_res = bootstrap_confidence_intervals(scores, n_bootstraps=1000, ci=0.95, random_state=42)

    assert "mean" in ci_res
    assert "ci_lower" in ci_res
    assert "ci_upper" in ci_res
    assert ci_res["ci_lower"] <= ci_res["mean"] <= ci_res["ci_upper"]
    assert abs(ci_res["mean"] - 0.75) < 0.05


if __name__ == "__main__":
    test_compute_decision_flip_rate()
    test_run_mcnemar_significance()
    test_bootstrap_confidence_intervals()
    print("All benchmark suite tests passed.")
