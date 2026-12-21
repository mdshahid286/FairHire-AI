import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from engine.nash_bargaining import nash_bargaining_decision
from engine.shapley import exact_shapley_values, bargaining_outcome_characteristic
from engine.fairness_escalation import escalate_disagreement_points, DEFAULT_ESCALATION_AMOUNT
from engine.audit_certificate import build_certificate


def test_escalation_triggers_on_career_gap_flag():
    """The Mobley v. Workday fact pattern: a candidate's experience score was
    penalized for an unexplained employment gap. The Fairness Agent catches
    it and flags it -- this should raise the fairness agent's own
    disagreement point, making a hire harder to justify without other agents
    compensating for the concern."""
    flags = ["experience_rationale_penalizes_gap_without_cause"]
    base_d = {"skills": 0.3, "experience": 0.3, "education": 0.3, "fairness": 0.5}

    result = escalate_disagreement_points(flags, base_d)

    assert result.triggered
    assert len(result.events) == 1
    assert result.events[0].category == "career_gap"
    assert result.disagreement_points["fairness"] == 0.5 + DEFAULT_ESCALATION_AMOUNT
    # only the targeted agent changes, nothing else
    assert result.disagreement_points["skills"] == base_d["skills"]
    print("test_escalation_triggers_on_career_gap_flag: PASS")


def test_escalation_does_not_trigger_on_clean_flags():
    flags = ["strong_technical_match", "no_concerns"]
    base_d = {"skills": 0.3, "experience": 0.3, "education": 0.3, "fairness": 0.5}

    result = escalate_disagreement_points(flags, base_d)

    assert not result.triggered
    assert result.disagreement_points == base_d
    print("test_escalation_does_not_trigger_on_clean_flags: PASS")


def test_escalation_caps_at_max_disagreement_point():
    flags = ["gap_penalty"] * 10  # deliberately excessive, to test the cap
    base_d = {"skills": 0.3, "experience": 0.3, "education": 0.3, "fairness": 0.9}

    result = escalate_disagreement_points(flags, base_d)

    assert result.disagreement_points["fairness"] <= 0.95
    print("test_escalation_caps_at_max_disagreement_point: PASS")


def test_escalation_can_flip_hire_to_reject():
    """The concrete payoff: show a case that would HIRE without escalation,
    but REJECTs once the proxy-reliance flag is taken into account -- this is
    the actual mechanism working end to end, not just adjusting a number."""
    utilities = {"skills": 0.75, "experience": 0.7, "education": 0.6, "fairness": 0.6}
    weights = {"skills": 0.25, "experience": 0.25, "education": 0.25, "fairness": 0.25}
    base_d = {"skills": 0.3, "experience": 0.3, "education": 0.3, "fairness": 0.5}

    baseline_decision = nash_bargaining_decision(utilities, weights, base_d)
    assert baseline_decision["decision"] == "hire", baseline_decision

    escalation = escalate_disagreement_points(
        ["experience_rationale_penalizes_gap_without_cause"], base_d
    )
    escalated_decision = nash_bargaining_decision(
        utilities, weights, escalation.disagreement_points, allow_compensatory=False
    )
    assert escalated_decision["decision"] == "reject", escalated_decision
    print("test_escalation_can_flip_hire_to_reject: PASS "
          f"(fairness disagreement point {base_d['fairness']} -> "
          f"{escalation.disagreement_points['fairness']})")


def test_certificate_builds_and_summarizes_a_hire():
    agents = ["skills", "experience", "education", "fairness"]
    utilities = {"skills": 0.8, "experience": 0.7, "education": 0.6, "fairness": 0.9}
    weights = {"skills": 0.25, "experience": 0.25, "education": 0.25, "fairness": 0.25}
    base_d = {"skills": 0.3, "experience": 0.3, "education": 0.3, "fairness": 0.3}

    escalation = escalate_disagreement_points(["no_concerns"], base_d)
    result = nash_bargaining_decision(utilities, weights, escalation.disagreement_points)

    explanation_pct = exact_shapley_values(
        agents, utilities, weights, escalation.disagreement_points
    )

    agent_outputs = {
        a: {"agent": a, "utility": utilities[a], "rationale": f"{a} rationale text", "flags": []}
        for a in agents
    }

    cert = build_certificate(
        candidate_id="cand_001",
        utilities=utilities,
        weights=weights,
        base_disagreement_points=base_d,
        bargaining_result=result,
        escalation_result=escalation,
        shapley_explanation_pct=explanation_pct,
        agent_outputs=agent_outputs,
    )

    assert cert.decision == "hire"
    assert cert.candidate_id == "cand_001"
    assert "HIRE" in cert.summary_line()
    assert cert.to_dict()["decision"] == "hire"
    print("test_certificate_builds_and_summarizes_a_hire: PASS")
    print("  " + cert.summary_line())


def test_certificate_builds_and_summarizes_a_reject_with_escalation():
    agents = ["skills", "experience", "education", "fairness"]
    utilities = {"skills": 0.75, "experience": 0.7, "education": 0.6, "fairness": 0.6}
    weights = {"skills": 0.25, "experience": 0.25, "education": 0.25, "fairness": 0.25}
    base_d = {"skills": 0.3, "experience": 0.3, "education": 0.3, "fairness": 0.5}

    escalation = escalate_disagreement_points(
        ["experience_rationale_penalizes_gap_without_cause"], base_d
    )
    result = nash_bargaining_decision(
        utilities, weights, escalation.disagreement_points, allow_compensatory=False
    )

    agent_outputs = {
        a: {"agent": a, "utility": utilities[a], "rationale": f"{a} rationale text",
            "flags": ["experience_rationale_penalizes_gap_without_cause"] if a == "fairness" else []}
        for a in agents
    }

    cert = build_certificate(
        candidate_id="cand_002",
        utilities=utilities,
        weights=weights,
        base_disagreement_points=base_d,
        bargaining_result=result,
        escalation_result=escalation,
        shapley_explanation_pct={},  # explanation is moot for a reject in this simplified test
        agent_outputs=agent_outputs,
    )

    assert cert.decision == "reject"
    assert len(cert.escalation_events) == 1
    assert "career_gap" in cert.summary_line()
    print("test_certificate_builds_and_summarizes_a_reject_with_escalation: PASS")
    print("  " + cert.summary_line())


if __name__ == "__main__":
    test_escalation_triggers_on_career_gap_flag()
    test_escalation_does_not_trigger_on_clean_flags()
    test_escalation_caps_at_max_disagreement_point()
    test_escalation_can_flip_hire_to_reject()
    test_certificate_builds_and_summarizes_a_hire()
    test_certificate_builds_and_summarizes_a_reject_with_escalation()
    print("\nAll compliance module tests passed.")
