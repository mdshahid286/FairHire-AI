import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from engine.nash_bargaining import nash_bargaining_decision
from engine.resilience import run_agent_safely, sanitize_agent_output, AgentStatus, DEFAULT_FALLBACK_UTILITY


def test_log_space_nash_product_matches_direct_product():
    """The new log-space computation must give the same numeric answer as
    the old direct-multiplication approach (within floating point tolerance)."""
    utilities = {"skills": 0.8, "experience": 0.7, "education": 0.6, "fairness": 0.9}
    weights = {"skills": 0.25, "experience": 0.25, "education": 0.25, "fairness": 0.25}
    d = {"skills": 0.3, "experience": 0.3, "education": 0.3, "fairness": 0.3}

    result = nash_bargaining_decision(utilities, weights, d)

    # Recompute the direct-multiplication way and compare.
    direct_product = 1.0
    for agent, gain in result["gains"].items():
        direct_product *= (1.0 + max(0.0, gain)) ** weights[agent]

    assert abs(result["nash_product"] - direct_product) < 1e-9, (result["nash_product"], direct_product)
    print(f"test_log_space_nash_product_matches_direct_product: PASS "
          f"(log-space={result['nash_product']:.6f}, direct={direct_product:.6f})")


def test_run_agent_safely_passes_through_clean_output():
    def clean_call():
        return {"agent": "skills", "utility": 0.8, "rationale": "Strong match.", "flags": []}

    output, status = run_agent_safely(clean_call, expected_agent="skills")
    assert status == AgentStatus.SUCCESS
    assert output["utility"] == 0.8
    print("test_run_agent_safely_passes_through_clean_output: PASS")


def test_run_agent_safely_falls_back_on_exception():
    def failing_call():
        raise RuntimeError("connection reset")

    output, status = run_agent_safely(failing_call, expected_agent="skills")
    assert status == AgentStatus.ERROR
    assert output["agent"] == "skills"
    assert output["utility"] == DEFAULT_FALLBACK_UTILITY
    assert "fallback_triggered" in output["flags"]
    assert "connection reset" in output["rationale"]
    print("test_run_agent_safely_falls_back_on_exception: PASS")


def test_run_agent_safely_falls_back_on_timeout():
    def timeout_call():
        raise TimeoutError("agent did not respond in 30s")

    output, status = run_agent_safely(timeout_call, expected_agent="experience")
    assert status == AgentStatus.TIMEOUT
    assert output["agent"] == "experience"
    print("test_run_agent_safely_falls_back_on_timeout: PASS")


def test_sanitize_falls_back_on_malformed_output():
    malformed = {"agent": "education", "utility": 1.5, "rationale": "oops", "flags": []}  # utility out of range

    output, status = sanitize_agent_output(malformed, expected_agent="education")
    assert status == AgentStatus.FALLBACK
    assert output["utility"] == DEFAULT_FALLBACK_UTILITY
    assert "Contract violation" in output["rationale"]
    print("test_sanitize_falls_back_on_malformed_output: PASS")


def test_sanitize_falls_back_on_non_dict():
    output, status = sanitize_agent_output(None, expected_agent="fairness")
    assert status == AgentStatus.FALLBACK
    assert output["agent"] == "fairness"
    print("test_sanitize_falls_back_on_non_dict: PASS")


def test_fallback_output_is_itself_contract_valid():
    """A fallback output must never itself break downstream contract validation."""
    from contract import validate_agent_output

    output, _ = run_agent_safely(lambda: (_ for _ in ()).throw(RuntimeError("boom")), expected_agent="fairness")
    validate_agent_output(output)  # should not raise
    print("test_fallback_output_is_itself_contract_valid: PASS")


def test_pipeline_survives_one_agent_failing_end_to_end():
    """Concrete payoff: three agents succeed, one fails -- the pipeline still
    produces a decision instead of crashing, using the neutral fallback
    utility for the failed agent."""
    def skills_call():
        return {"agent": "skills", "utility": 0.85, "rationale": "Great fit.", "flags": []}

    def experience_call():
        return {"agent": "experience", "utility": 0.75, "rationale": "Solid history.", "flags": []}

    def education_call():
        raise RuntimeError("provider API returned 500")

    def fairness_call():
        return {"agent": "fairness", "utility": 0.9, "rationale": "No concerns.", "flags": []}

    outputs = {}
    statuses = {}
    for name, call in [("skills", skills_call), ("experience", experience_call),
                        ("education", education_call), ("fairness", fairness_call)]:
        out, status = run_agent_safely(call, expected_agent=name)
        outputs[name] = out
        statuses[name] = status

    utilities = {a: out["utility"] for a, out in outputs.items()}
    weights = {"skills": 0.25, "experience": 0.25, "education": 0.25, "fairness": 0.25}
    d = {"skills": 0.3, "experience": 0.3, "education": 0.3, "fairness": 0.3}

    result = nash_bargaining_decision(utilities, weights, d)

    assert statuses["education"] == AgentStatus.ERROR
    assert result["decision"] in ("hire", "reject")  # didn't crash
    print(f"test_pipeline_survives_one_agent_failing_end_to_end: PASS "
          f"(decision={result['decision']}, education fell back to utility={utilities['education']})")


if __name__ == "__main__":
    test_log_space_nash_product_matches_direct_product()
    test_run_agent_safely_passes_through_clean_output()
    test_run_agent_safely_falls_back_on_exception()
    test_run_agent_safely_falls_back_on_timeout()
    test_sanitize_falls_back_on_malformed_output()
    test_sanitize_falls_back_on_non_dict()
    test_fallback_output_is_itself_contract_valid()
    test_pipeline_survives_one_agent_failing_end_to_end()
    print("\nAll resilience tests passed.")
