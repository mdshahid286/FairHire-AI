import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from engine.nash_bargaining import nash_bargaining_decision, compute_log_surplus_score
from engine.shapley import (
    exact_shapley_values, utility_gain_characteristic, normalize_to_weights,
    continuous_synergy_characteristic, bargaining_outcome_characteristic,
)


def test_compute_log_surplus_score():
    utilities = {"skills": 0.8, "experience": 0.7, "education": 0.2, "fairness": 0.9}
    weights = {"skills": 0.25, "experience": 0.25, "education": 0.25, "fairness": 0.25}
    d = {"skills": 0.3, "experience": 0.3, "education": 0.3, "fairness": 0.3}

    # education gain is -0.1, clamped to 0.0 (log(1.0) = 0.0)
    score = compute_log_surplus_score(utilities, weights, d)
    assert score > 0.0
    print("test_compute_log_surplus_score: PASS")


def test_nash_bargaining_compensatory_hire():
    utilities = {"skills": 0.8, "experience": 0.7, "education": 0.6, "fairness": 0.9}
    weights = {"skills": 0.25, "experience": 0.25, "education": 0.25, "fairness": 0.25}
    d = {"skills": 0.3, "experience": 0.3, "education": 0.3, "fairness": 0.3}

    result = nash_bargaining_decision(utilities, weights, d, threshold=0.15, allow_compensatory=True)
    assert result["decision"] == "hire", result
    assert result["surplus_score"] >= 0.15
    assert result["threshold"] == 0.15
    assert "hire" in result["reason"]
    print("test_nash_bargaining_compensatory_hire: PASS")


def test_nash_bargaining_compensatory_allows_one_agent_below_disagreement():
    """In compensatory mode, high utilities in skills/exp/fairness compensate for education."""
    utilities = {"skills": 0.8, "experience": 0.7, "education": 0.2, "fairness": 0.9}
    weights = {"skills": 0.25, "experience": 0.25, "education": 0.25, "fairness": 0.25}
    d = {"skills": 0.3, "experience": 0.3, "education": 0.3, "fairness": 0.3}

    result = nash_bargaining_decision(utilities, weights, d, threshold=0.15, allow_compensatory=True)
    assert result["decision"] == "hire", result
    assert result["gains"]["education"] < 0
    print("test_nash_bargaining_compensatory_allows_one_agent_below_disagreement: PASS")


def test_nash_bargaining_strict_veto_rejects_when_one_agent_loses():
    """When allow_compensatory=False, strict u_i > d_i veto rejects non-gaining agents."""
    utilities = {"skills": 0.8, "experience": 0.7, "education": 0.2, "fairness": 0.9}
    weights = {"skills": 0.25, "experience": 0.25, "education": 0.25, "fairness": 0.25}
    d = {"skills": 0.3, "experience": 0.3, "education": 0.3, "fairness": 0.3}

    result = nash_bargaining_decision(utilities, weights, d, threshold=0.15, allow_compensatory=False)
    assert result["decision"] == "reject", result
    assert "Strict veto triggered" in result["reason"]
    assert "education" in result["reason"]
    print("test_nash_bargaining_strict_veto_rejects_when_one_agent_loses: PASS")


def test_nash_bargaining_rejects_when_below_threshold():
    """Even if compensatory, rejects if overall surplus_score < threshold."""
    utilities = {"skills": 0.32, "experience": 0.31, "education": 0.31, "fairness": 0.32}
    weights = {"skills": 0.25, "experience": 0.25, "education": 0.25, "fairness": 0.25}
    d = {"skills": 0.3, "experience": 0.3, "education": 0.3, "fairness": 0.3}

    result = nash_bargaining_decision(utilities, weights, d, threshold=0.15, allow_compensatory=True)
    assert result["decision"] == "reject", result
    assert result["surplus_score"] < 0.15
    print("test_nash_bargaining_rejects_when_below_threshold: PASS")


def test_nash_bargaining_rejects_weight_mismatch():
    utilities = {"skills": 0.8}
    weights = {"skills": 0.5}
    d = {"skills": 0.3}
    try:
        nash_bargaining_decision(utilities, weights, d)
        assert False, "should have raised ValueError"
    except ValueError:
        print("test_nash_bargaining_rejects_weight_mismatch: PASS")


def test_continuous_synergy_characteristic_formula():
    agents = ["skills", "experience"]
    utilities = {"skills": 0.8, "experience": 0.7}
    weights = {"skills": 0.6, "experience": 0.4}
    d = {"skills": 0.3, "experience": 0.3}

    # Empty subset
    assert continuous_synergy_characteristic(frozenset(), utilities, weights, d) == 0.0

    # Single agent
    v_skills = continuous_synergy_characteristic(frozenset(["skills"]), utilities, weights, d)
    expected_skills = (1.0 + (0.8 - 0.3)) * 0.6
    assert abs(v_skills - expected_skills) < 1e-9

    # Pair
    v_pair = continuous_synergy_characteristic(frozenset(agents), utilities, weights, d)
    expected_pair = ((1.5 * 1.4) ** 0.5) * (0.6 + 0.4)
    assert abs(v_pair - expected_pair) < 1e-9
    print("test_continuous_synergy_characteristic_formula: PASS")


def test_shapley_values_sum_to_100_percent():
    agents = ["skills", "experience", "education", "fairness"]
    utilities = {"skills": 0.9, "experience": 0.7, "education": 0.4, "fairness": 0.8}
    weights = {"skills": 0.25, "experience": 0.25, "education": 0.25, "fairness": 0.25}
    d = {"skills": 0.3, "experience": 0.3, "education": 0.3, "fairness": 0.3}

    shapley_pct = exact_shapley_values(agents, utilities, weights, d)
    assert abs(sum(shapley_pct.values()) - 100.0) < 1e-6
    # Agent with highest utility (skills: 0.9) should receive highest attribution
    assert shapley_pct["skills"] > shapley_pct["education"]
    # Check that it doesn't collapse to 25/25/25/25
    assert not all(v == 25.0 for v in shapley_pct.values())
    print(f"test_shapley_values_sum_to_100_percent: PASS ({shapley_pct})")


def test_shapley_raw_efficiency_holds():
    """Efficiency property holds for raw unnormalized Shapley values."""
    agents = ["skills", "experience", "education", "fairness"]
    utilities = {"skills": 0.8, "experience": 0.7, "education": 0.5, "fairness": 0.9}
    weights = {"skills": 0.25, "experience": 0.25, "education": 0.25, "fairness": 0.25}
    d = {"skills": 0.3, "experience": 0.3, "education": 0.3, "fairness": 0.3}

    raw_shapley = exact_shapley_values(agents, utilities, weights, d, normalize=False)
    v_full = continuous_synergy_characteristic(frozenset(agents), utilities, weights, d)
    v_empty = continuous_synergy_characteristic(frozenset(), utilities, weights, d)

    total = sum(raw_shapley.values())
    assert abs(total - (v_full - v_empty)) < 1e-9, (total, v_full, v_empty)
    print("test_shapley_raw_efficiency_holds: PASS")


def test_normalize_to_weights_sums_to_one():
    raw = {"skills": 0.4, "experience": 0.1, "education": -0.05, "fairness": 0.3}
    normalized = normalize_to_weights(raw)
    assert abs(sum(normalized.values()) - 1.0) < 1e-9
    assert all(w > 0 for w in normalized.values())
    print("test_normalize_to_weights_sums_to_one: PASS")


if __name__ == "__main__":
    test_compute_log_surplus_score()
    test_nash_bargaining_compensatory_hire()
    test_nash_bargaining_compensatory_allows_one_agent_below_disagreement()
    test_nash_bargaining_strict_veto_rejects_when_one_agent_loses()
    test_nash_bargaining_rejects_when_below_threshold()
    test_nash_bargaining_rejects_weight_mismatch()
    test_continuous_synergy_characteristic_formula()
    test_shapley_values_sum_to_100_percent()
    test_shapley_raw_efficiency_holds()
    test_normalize_to_weights_sums_to_one()
    print("\nAll engine tests passed.")
