"""
Continuous Thresholded Log-Surplus Nash Bargaining Engine.

Replaces the unweighted conjunctive veto with a continuous compensatory decision rule:
- Calculates surplus score: sum(w_i * ln(1 + max(0, u_i - d_i)))
- In compensatory mode (default), decisions are made based on whether surplus_score >= threshold,
  allowing bargaining weights to genuinely impact the outcome.
- Supports strict non-compensatory veto mode via allow_compensatory=False.
"""

from math import isclose, log, exp
from typing import Dict, Any, Optional


def compute_log_surplus_score(utilities: Dict[str, float], weights: Dict[str, float],
                              disagreement_points: Dict[str, float]) -> float:
    """
    Calculates the continuous surplus score:
        sum(w_i * ln(1 + max(0, u_i - d_i)))
    Clamps surplus to a minimum of 0.0 before adding 1, avoiding log(0) domain errors.
    """
    score = 0.0
    for agent, utility in utilities.items():
        w_i = weights[agent]
        d_i = disagreement_points[agent]
        gain = utility - d_i
        surplus = max(0.0, gain)
        score += w_i * log(1.0 + surplus)
    return score


def nash_bargaining_decision(utilities: Dict[str, float], weights: Dict[str, float],
                            disagreement_points: Dict[str, float],
                            threshold: float = 0.15,
                            allow_compensatory: bool = True) -> Dict[str, Any]:
    """
    Evaluates candidate hire/reject decision using Continuous Thresholded Log-Surplus rule.

    Parameters:
        utilities: dict of agent utilities {agent_id: score}
        weights: dict of bargaining weights summing to 1.0
        disagreement_points: dict of fallback disagreement thresholds
        threshold: float threshold for log-surplus score (default 0.15)
        allow_compensatory: bool indicating whether to allow strong agents to compensate
                            for lower agents (default True). If False, enforces strict u_i > d_i veto.

    Returns:
        Dict with "decision", "surplus_score", "gains", "threshold", and "reason".
    """
    agents = utilities.keys()
    if agents != weights.keys() or agents != disagreement_points.keys():
        raise ValueError("utilities, weights, and disagreement_points must all have the same agent keys")

    if not isclose(sum(weights.values()), 1.0, abs_tol=1e-6):
        raise ValueError(f"weights must sum to 1.0, got {sum(weights.values())}")

    gains = {agent: utilities[agent] - disagreement_points[agent] for agent in agents}
    surplus_score = compute_log_surplus_score(utilities, weights, disagreement_points)

    if allow_compensatory:
        # Compensatory mode: bypass strict u_i > d_i veto; strictly decide based on surplus_score >= threshold
        if surplus_score >= threshold:
            decision = "hire"
            reason = (
                f"Continuous log-surplus score ({surplus_score:.4f}) meets or exceeds "
                f"threshold ({threshold:.4f}); compensatory agreement reached (hire)."
            )
        else:
            decision = "reject"
            reason = (
                f"Continuous log-surplus score ({surplus_score:.4f}) falls below "
                f"threshold ({threshold:.4f}); candidate rejected."
            )
    else:
        # Non-compensatory mode: enforce strict u_i > d_i veto
        non_gaining_agents = [agent for agent, gain in gains.items() if gain <= 0]
        if non_gaining_agents:
            decision = "reject"
            reason = (
                f"Strict veto triggered: {non_gaining_agents} did not gain relative to "
                f"disagreement point (allow_compensatory=False)."
            )
        else:
            if surplus_score >= threshold:
                decision = "hire"
                reason = (
                    f"All agents gain relative to disagreement point and surplus score "
                    f"({surplus_score:.4f}) meets threshold ({threshold:.4f})."
                )
            else:
                decision = "reject"
                reason = (
                    f"Surplus score ({surplus_score:.4f}) falls below threshold "
                    f"({threshold:.4f}) despite positive individual gains."
                )

    return {
        "decision": decision,
        "surplus_score": surplus_score,
        "gains": gains,
        "threshold": threshold,
        "reason": reason,
        "nash_product": exp(surplus_score) if decision == "hire" else None,
        "log_nash_product": surplus_score if decision == "hire" else None,
    }
