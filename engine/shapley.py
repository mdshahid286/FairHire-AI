"""
Shapley Value Attribution Engine for Multi-Agent Hiring.

Implements exact Shapley value attribution using continuous coalitional synergy:
- Superadditive continuous synergy characteristic function:
  v(S) = (Product_{i in S} (1 + max(0, u_i - d_i)))^(1 / |S|) * (Sum_{i in S} w_i)
- Eliminates the 25/25/25/25 collapse of binary hire/reject thresholds.
- Normalizes attributions so they sum to exactly 100.0%.
"""

import itertools
from math import factorial
from typing import List, Dict, Callable, Optional, Union


def _all_subsets(agents):
    for r in range(len(agents) + 1):
        for combo in itertools.combinations(agents, r):
            yield frozenset(combo)


def continuous_synergy_characteristic(subset: frozenset, utilities: dict, weights: dict,
                                      disagreement_points: dict) -> float:
    """
    Computes superadditive coalitional synergy:
        v(S) = (Product_{i in S} (1 + max(0, u_i - d_i)))^(1 / |S|) * (Sum_{i in S} w_i)
    v(empty set) = 0.0 by convention.
    """
    if not subset:
        return 0.0

    prod = 1.0
    sum_w = 0.0
    for agent in subset:
        gain = utilities[agent] - disagreement_points[agent]
        surplus = max(0.0, gain)
        prod *= (1.0 + surplus)
        sum_w += weights[agent]

    geo_mean = prod ** (1.0 / len(subset))
    return float(geo_mean * sum_w)


# Backward-compatible alias
bargaining_outcome_characteristic = continuous_synergy_characteristic


def exact_shapley_values(agents: list,
                         value_function_or_utilities: Union[Callable, dict] = None,
                         weights_arg: dict = None,
                         disagreement_points_arg: dict = None,
                         *,
                         utilities: dict = None,
                         weights: dict = None,
                         disagreement_points: dict = None,
                         value_function: Callable = None,
                         normalize: bool = True) -> dict:
    """
    Computes exact Shapley values across agents using the continuous synergy characteristic function
    (or a provided custom characteristic function).

    Parameters:
        agents: list of agent identifiers
        value_function_or_utilities: either a characteristic callable v(subset) -> float,
                                     or a dict of agent utilities
        weights_arg: dict of agent weights (if positional)
        disagreement_points_arg: dict of disagreement points (if positional)
        utilities: dict of agent utilities (keyword)
        weights: dict of agent weights (keyword)
        disagreement_points: dict of disagreement points (keyword)
        value_function: characteristic callable (keyword)
        normalize: bool, if True normalizes outputs to sum to exactly 100.0% as rounded floats.

    Returns:
        dict mapping agent -> Shapley attribution percentage (or raw value if normalize=False)
    """
    n = len(agents)
    if n == 0:
        return {}

    # Resolve characteristic function
    fn = None
    if callable(value_function_or_utilities):
        fn = value_function_or_utilities
    elif isinstance(value_function_or_utilities, dict):
        u = value_function_or_utilities
        w = weights_arg or weights
        d = disagreement_points_arg or disagreement_points
        if w is None or d is None:
            raise ValueError("weights and disagreement_points are required when passing utilities dict")
        fn = lambda s: continuous_synergy_characteristic(s, u, w, d)
    elif value_function is not None:
        fn = value_function
    else:
        u = utilities
        w = weights or weights_arg
        d = disagreement_points or disagreement_points_arg
        if u is not None and w is not None and d is not None:
            fn = lambda s: continuous_synergy_characteristic(s, u, w, d)
        else:
            raise ValueError("Must provide either a value_function or (utilities, weights, disagreement_points)")

    subsets = list(_all_subsets(agents))
    v = {s: fn(s) for s in subsets}

    shapley_values = {}
    for agent in agents:
        others = [a for a in agents if a != agent]
        total = 0.0
        for r in range(len(others) + 1):
            for combo in itertools.combinations(others, r):
                S = frozenset(combo)
                S_with_agent = S | {agent}
                marginal_contribution = v[S_with_agent] - v[S]
                weight = (factorial(len(S)) * factorial(n - len(S) - 1)) / factorial(n)
                total += weight * marginal_contribution
        shapley_values[agent] = total

    if not normalize:
        return shapley_values

    # Normalize to exactly 100.0%
    total_val = sum(shapley_values.values())
    if total_val <= 0:
        base = round(100.0 / n, 1)
        normalized = {agent: base for agent in agents}
        diff = round(100.0 - sum(normalized.values()), 1)
        if diff != 0:
            normalized[agents[0]] = round(normalized[agents[0]] + diff, 1)
        return normalized

    pcts = {agent: (val / total_val) * 100.0 for agent, val in shapley_values.items()}
    rounded = {agent: round(val, 1) for agent, val in pcts.items()}
    diff = round(100.0 - sum(rounded.values()), 1)
    if diff != 0:
        target_agent = max(rounded, key=lambda a: pcts[a])
        rounded[target_agent] = round(rounded[target_agent] + diff, 1)

    return rounded


def normalize_to_weights(shapley_values: dict) -> dict:
    epsilon = 1e-6
    floored = {agent: max(val, epsilon) for agent, val in shapley_values.items()}
    total = sum(floored.values())
    return {agent: val / total for agent, val in floored.items()}


def utility_gain_characteristic(subset: frozenset, utilities: dict, disagreement_points: dict) -> float:
    return sum(utilities[a] - disagreement_points[a] for a in subset)


def validation_accuracy_characteristic(subset: frozenset, validation_set: list, decision_fn) -> float:
    if not subset:
        return 0.0

    correct = 0
    for example in validation_set:
        subset_utilities = {agent: example["utilities"][agent] for agent in subset}
        predicted = decision_fn(subset_utilities)
        if predicted == example["ground_truth"]:
            correct += 1

    return correct / len(validation_set) if validation_set else 0.0
