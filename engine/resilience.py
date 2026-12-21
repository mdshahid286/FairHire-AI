"""
Agent resilience layer -- graceful handling of agent timeouts, exceptions,
and malformed/out-of-range output.

MOTIVATION: Team_Task_Assignment.md's constraints for Person C's lane say the
integration layer "must handle malformed or missing agent output gracefully
(e.g. an agent times out) -- decide and document a fallback ... rather than
crashing." This was still an open item. This module implements it, ported
from the design of a teammate's parallel implementation of this same engine
(status-tagged fallback outputs) but adapted to OUR interface contract
(agent/utility/rationale/flags) rather than replacing it.

Zero LLM calls -- this only wraps and validates calls a caller supplies.
"""

from enum import Enum

from contract import validate_agent_output, ContractViolation

# If an agent fails, what utility do we substitute? Defaulting to the
# project's placeholder disagreement point (0.3) means a failed agent
# contributes ~zero net gain by default -- it doesn't silently push the
# decision toward hire OR reject, it just becomes neutral. Override per-call
# if a different fallback policy is agreed with the team.
DEFAULT_FALLBACK_UTILITY = 0.3


class AgentStatus(str, Enum):
    SUCCESS = "SUCCESS"
    TIMEOUT = "TIMEOUT"
    ERROR = "ERROR"
    FALLBACK = "FALLBACK"  # output existed but failed contract validation


def build_fallback_output(agent_name: str, reason: str,
                           fallback_utility: float = DEFAULT_FALLBACK_UTILITY) -> dict:
    """A contract-shaped dict standing in for a failed agent. Always valid
    against contract.validate_agent_output -- the pipeline downstream never
    needs to special-case a fallback."""
    return {
        "agent": agent_name,
        "utility": fallback_utility,
        "rationale": f"[FALLBACK TRIGGERED] {reason}",
        "flags": ["fallback_triggered"],
    }


def sanitize_agent_output(raw_output, expected_agent: str,
                           fallback_utility: float = DEFAULT_FALLBACK_UTILITY) -> tuple:
    """
    Validate a raw agent output against the interface contract without
    raising. Returns (output_dict, status) -- output_dict is ALWAYS
    contract-valid, either the original (if valid) or a generated fallback.
    """
    if not isinstance(raw_output, dict):
        return (
            build_fallback_output(
                expected_agent, f"Raw output is not a dict (got {type(raw_output).__name__})", fallback_utility
            ),
            AgentStatus.FALLBACK,
        )

    try:
        validate_agent_output(raw_output)
    except ContractViolation as e:
        return (
            build_fallback_output(expected_agent, f"Contract violation: {e}", fallback_utility),
            AgentStatus.FALLBACK,
        )

    if raw_output["agent"] != expected_agent:
        return (
            build_fallback_output(
                expected_agent,
                f"Agent name mismatch: expected {expected_agent!r}, got {raw_output['agent']!r}",
                fallback_utility,
            ),
            AgentStatus.FALLBACK,
        )

    return raw_output, AgentStatus.SUCCESS


def run_agent_safely(call_fn, expected_agent: str,
                      fallback_utility: float = DEFAULT_FALLBACK_UTILITY) -> tuple:
    """
    call_fn: a zero-argument callable that performs the actual agent call,
             e.g. lambda: skills_agent.evaluate(resume_text, job_description)
    expected_agent: the agent name this call is supposed to produce.

    Wraps invocation + validation so ONE agent failing (timeout, exception,
    malformed JSON after retries) never crashes the whole candidate's
    evaluation. Always returns (output_dict, status) -- never raises.
    """
    try:
        raw_output = call_fn()
    except TimeoutError as e:
        return build_fallback_output(expected_agent, f"Agent timed out: {e}", fallback_utility), AgentStatus.TIMEOUT
    except Exception as e:
        return (
            build_fallback_output(expected_agent, f"Agent raised {type(e).__name__}: {e}", fallback_utility),
            AgentStatus.ERROR,
        )

    return sanitize_agent_output(raw_output, expected_agent, fallback_utility)
