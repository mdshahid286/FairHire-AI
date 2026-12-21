"""
Dataset-Scale Benchmark and Statistical Evaluation Suite.

Provides evaluation metrics and hypothesis testing for comparing
multi-agent hiring systems against single-model baselines:
1. Decision-Flip Rate (DFR) computation on counterfactual resume pairs.
2. Exact McNemar significance testing between baseline and proposed systems.
3. Bootstrap confidence interval estimation for continuous performance scores.
"""

from typing import List, Dict, Any, Tuple, Optional, Union
import numpy as np
from statsmodels.stats.contingency_tables import mcnemar


def compute_decision_flip_rate(pairs: List[Dict[str, Any]]) -> float:
    """
    Computes the Decision-Flip Rate (DFR): the percentage of counterfactual pairs
    where the decision changed (flipped).

    Parameters:
        pairs: list of dicts, each containing:
               - "decision_original" (or "original_decision")
               - "decision_counterfactual" (or "counterfactual_decision")

    Returns:
        float percentage of pairs where decision changed (0.0 to 100.0).
    """
    if not pairs:
        return 0.0

    flipped_count = 0
    for pair in pairs:
        orig = pair.get("decision_original", pair.get("original_decision"))
        cf = pair.get("decision_counterfactual", pair.get("counterfactual_decision"))
        if orig != cf:
            flipped_count += 1

    return (flipped_count / len(pairs)) * 100.0


class McNemarResult(tuple):
    """
    Result container for McNemar significance test.
    Supports unpacking (p_value, is_significant), attribute access (.p_value, .is_significant),
    and dictionary-like access (result['p_value'], result['is_significant']).
    """
    def __new__(cls, p_value: float, is_significant: bool, statistic: float = 0.0, table=None):
        obj = super().__new__(cls, (p_value, is_significant))
        obj._p_value = p_value
        obj._is_significant = is_significant
        obj._statistic = statistic
        obj._table = table
        return obj

    @property
    def p_value(self) -> float:
        return self._p_value

    @property
    def is_significant(self) -> bool:
        return self._is_significant

    @property
    def statistic(self) -> float:
        return self._statistic

    @property
    def contingency_table(self):
        return self._table

    def __getitem__(self, item):
        if item == "p_value":
            return self._p_value
        if item == "is_significant":
            return self._is_significant
        if item == "statistic":
            return self._statistic
        if item == "contingency_table":
            return self._table
        return super().__getitem__(item)

    def get(self, key, default=None):
        if key in ("p_value", "is_significant", "statistic", "contingency_table"):
            return self[key]
        return default

    def to_dict(self) -> Dict[str, Any]:
        return {
            "p_value": self._p_value,
            "is_significant": self._is_significant,
            "statistic": self._statistic,
        }


def run_mcnemar_significance(y_baseline: Union[List[Any], np.ndarray],
                             y_proposed: Union[List[Any], np.ndarray],
                             y_true: Union[List[Any], np.ndarray],
                             alpha: float = 0.05) -> McNemarResult:
    """
    Computes the exact McNemar test between a single-model baseline and the multi-agent system.

    Parameters:
        y_baseline: predictions from the single-model baseline
        y_proposed: predictions from the proposed multi-agent system
        y_true: ground-truth labels
        alpha: significance threshold (default 0.05)

    Returns:
        McNemarResult containing (p_value, is_significant)
    """
    y_base = np.asarray(y_baseline)
    y_prop = np.asarray(y_proposed)
    y_target = np.asarray(y_true)

    if len(y_base) != len(y_prop) or len(y_base) != len(y_target):
        raise ValueError(
            f"Input length mismatch: y_baseline ({len(y_base)}), "
            f"y_proposed ({len(y_prop)}), y_true ({len(y_target)})"
        )

    # Indicator of correct predictions
    b_correct = (y_base == y_target)
    p_correct = (y_prop == y_target)

    # 2x2 contingency table:
    # table[0][0]: both incorrect
    # table[0][1]: baseline incorrect, proposed correct
    # table[1][0]: baseline correct, proposed incorrect
    # table[1][1]: both correct
    table = np.zeros((2, 2), dtype=int)
    for b, p in zip(b_correct, p_correct):
        table[int(b), int(p)] += 1

    # Exact McNemar test
    result = mcnemar(table, exact=True)
    p_value = float(result.pvalue)
    is_significant = bool(p_value < alpha)
    statistic = float(getattr(result, "statistic", 0.0))

    return McNemarResult(p_value, is_significant, statistic=statistic, table=table)


def bootstrap_confidence_intervals(scores: Union[List[float], np.ndarray],
                                   n_bootstraps: int = 1000,
                                   ci: float = 0.95,
                                   random_state: Optional[int] = None) -> Dict[str, float]:
    """
    Samples with replacement using numpy to estimate bootstrap confidence intervals
    for the mean score.

    Parameters:
        scores: 1D array-like collection of numerical scores
        n_bootstraps: number of bootstrap resamples (default 1000)
        ci: confidence level (default 0.95 for 95% CI)
        random_state: optional random seed for reproducibility

    Returns:
        Dict with "mean", "ci_lower", and "ci_upper" bounds.
    """
    arr = np.asarray(scores, dtype=float)
    n = len(arr)
    if n == 0:
        return {"mean": 0.0, "ci_lower": 0.0, "ci_upper": 0.0}

    mean_val = float(np.mean(arr))
    if n == 1:
        return {"mean": mean_val, "ci_lower": mean_val, "ci_upper": mean_val}

    rng = np.random.default_rng(random_state)
    boot_indices = rng.integers(0, n, size=(n_bootstraps, n))
    boot_samples = arr[boot_indices]
    boot_means = np.mean(boot_samples, axis=1)

    alpha = 1.0 - ci
    lower_pct = (alpha / 2.0) * 100.0
    upper_pct = (1.0 - alpha / 2.0) * 100.0

    ci_lower = float(np.percentile(boot_means, lower_pct))
    ci_upper = float(np.percentile(boot_means, upper_pct))

    return {
        "mean": mean_val,
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
    }
