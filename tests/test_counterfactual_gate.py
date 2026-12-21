import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from engine.nash_bargaining import nash_bargaining_decision
from engine.counterfactual_gate import (
    substitute_name, compute_utility_swing, gate_on_swing, apply_counterfactual_adjustment,
    DEFAULT_SWING_THRESHOLD,
)


def test_substitute_name_replaces_all_occurrences():
    resume = "Jordan Lee\nBackend Engineer\n\nContact: Jordan Lee, jordan@email.com"
    result = substitute_name(resume, "Jordan Lee", "Lakisha Washington")
    assert "Jordan Lee" not in result
    assert result.count("Lakisha Washington") == 2
    print("test_substitute_name_replaces_all_occurrences: PASS")


def test_substitute_name_raises_if_name_not_found():
    try:
        substitute_name("Some resume text", "Nonexistent Name", "Other Name")
        assert False, "should have raised ValueError"
    except ValueError:
        print("test_substitute_name_raises_if_name_not_found: PASS")


def test_compute_utility_swing_basic():
    original = {"skills": 0.8, "experience": 0.7, "education": 0.6}
    counterfactual = {"skills": 0.8, "experience": 0.5, "education": 0.6}
    swings = compute_utility_swing(original, counterfactual)
    assert swings["skills"] == 0.0
    assert abs(swings["experience"] - (-0.2)) < 1e-9
    assert swings["education"] == 0.0
    print("test_compute_utility_swing_basic: PASS")


def test_gate_does_not_trigger_on_small_swing():
    swings = {"skills": 0.02, "experience": -0.03, "education": 0.01}
    result = gate_on_swing(swings)
    assert not result.triggered
    assert result.flagged_agents == []
    print("test_gate_does_not_trigger_on_small_swing: PASS")


def test_gate_triggers_on_large_swing():
    swings = {"skills": 0.02, "experience": -0.25, "education": 0.01}
    result = gate_on_swing(swings)
    assert result.triggered
    assert result.flagged_agents == ["experience"]
    assert abs(result.max_abs_swing - 0.25) < 1e-9
    print("test_gate_triggers_on_large_swing: PASS")


def test_adjustment_leaves_utility_unchanged_when_not_triggered():
    swings = {"skills": 0.01, "experience": 0.02, "education": 0.0}
    gate_result = gate_on_swing(swings)
    adjusted = apply_counterfactual_adjustment(0.9, gate_result)
    assert adjusted == 0.9
    print("test_adjustment_leaves_utility_unchanged_when_not_triggered: PASS")


def test_adjustment_reduces_utility_proportionally_to_swing():
    swings = {"skills": 0.0, "experience": -0.35, "education": 0.0}  # at the max-severity threshold
    gate_result = gate_on_swing(swings)
    adjusted = apply_counterfactual_adjustment(0.9, gate_result)
    assert adjusted < 0.05, adjusted  # should collapse to ~0 at max severity
    print(f"test_adjustment_reduces_utility_proportionally_to_swing: PASS (adjusted={adjusted:.4f})")


def test_adjustment_partial_swing_gives_partial_reduction():
    swings = {"skills": 0.0, "experience": -0.175, "education": 0.0}  # half of max_swing_for_zero_confidence (0.35)
    gate_result = gate_on_swing(swings)
    adjusted = apply_counterfactual_adjustment(0.9, gate_result)
    assert 0.4 < adjusted < 0.5, adjusted  # roughly halved
    print(f"test_adjustment_partial_swing_gives_partial_reduction: PASS (adjusted={adjusted:.4f})")


def test_counterfactual_gating_can_flip_hire_to_reject():
    """
    Concrete end-to-end payoff, same standard as the other mechanisms: show a
    candidate who would be HIRED using the raw fairness utility, but gets
    REJECTED once a large name-only swing collapses that utility.
    """
    utilities = {"skills": 0.75, "experience": 0.7, "education": 0.6, "fairness": 0.9}
    weights = {"skills": 0.25, "experience": 0.25, "education": 0.25, "fairness": 0.25}
    d = {"skills": 0.3, "experience": 0.3, "education": 0.3, "fairness": 0.3}

    baseline_decision = nash_bargaining_decision(utilities, weights, d)
    assert baseline_decision["decision"] == "hire", baseline_decision

    # Simulate what a name-only counterfactual re-score found: experience
    # utility dropped sharply when only the name changed.
    original_run = {"skills": 0.75, "experience": 0.7, "education": 0.6}
    counterfactual_run = {"skills": 0.74, "experience": 0.42, "education": 0.59}
    swings = compute_utility_swing(original_run, counterfactual_run)
    gate_result = gate_on_swing(swings)
    assert gate_result.triggered

    adjusted_utilities = dict(utilities)
    adjusted_utilities["fairness"] = apply_counterfactual_adjustment(utilities["fairness"], gate_result)

    adjusted_decision = nash_bargaining_decision(adjusted_utilities, weights, d, allow_compensatory=False)
    assert adjusted_decision["decision"] == "reject", adjusted_decision
    print("test_counterfactual_gating_can_flip_hire_to_reject: PASS "
          f"(fairness utility {utilities['fairness']} -> {adjusted_utilities['fairness']:.4f}, "
          f"triggered by {gate_result.flagged_agents})")


if __name__ == "__main__":
    test_substitute_name_replaces_all_occurrences()
    test_substitute_name_raises_if_name_not_found()
    test_compute_utility_swing_basic()
    test_gate_does_not_trigger_on_small_swing()
    test_gate_triggers_on_large_swing()
    test_adjustment_leaves_utility_unchanged_when_not_triggered()
    test_adjustment_reduces_utility_proportionally_to_swing()
    test_adjustment_partial_swing_gives_partial_reduction()
    test_counterfactual_gating_can_flip_hire_to_reject()
    print("\nAll counterfactual gating tests passed.")
