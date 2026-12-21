"""
Bargaining decision certificates -- structured, auditable records of a single
hire/reject decision.

MOTIVATION: courts and regulators are now explicit about what they want from
automated hiring tools -- transparency, detailed explanations of how candidate
scores are calculated, annual bias audits, and a human able to understand
"the why" behind an AI's ranking. This module doesn't invent new math; it
packages the outputs Person C's engine already produces (bargaining gains,
escalation events, Shapley attribution) into ONE serializable, timestamped
record designed to answer exactly those questions -- so "explainability" is a
structural property of every decision, not a report generated after the fact.

Zero LLM calls -- pure formatting/serialization of already-computed values.
"""

from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from typing import Optional


@dataclass
class DecisionCertificate:
    candidate_id: str
    timestamp_utc: str
    decision: str                      # "hire" | "reject"
    utilities: dict
    weights: dict
    base_disagreement_points: dict
    final_disagreement_points: dict
    escalation_events: list            # list of dicts (from EscalationEvent)
    gains: dict                        # utility - disagreement_point per agent, post-escalation
    non_gaining_agents: list
    nash_product: Optional[float]
    shapley_explanation_pct: dict
    agent_rationales: dict             # agent -> rationale text, for human review
    agent_flags: dict                  # agent -> flags list
    agent_statuses: dict = field(default_factory=dict)  # agent -> "SUCCESS"|"TIMEOUT"|"ERROR"|"FALLBACK"

    def to_dict(self) -> dict:
        return asdict(self)

    def summary_line(self) -> str:
        """One-line human-readable summary, e.g. for a log or dashboard row."""
        fallback_note = ""
        non_success = [a for a, s in self.agent_statuses.items() if s != "SUCCESS"]
        if non_success:
            fallback_note = f"; fell back for: {', '.join(non_success)}"
        if self.decision == "reject":
            reasons = ", ".join(self.non_gaining_agents) if self.non_gaining_agents else "unspecified"
            escalated = ", ".join(sorted({e["category"] for e in self.escalation_events}))
            escalation_note = f"; proxy-reliance concerns escalated: {escalated}" if escalated else ""
            return f"[{self.timestamp_utc}] {self.candidate_id}: REJECT (no gain: {reasons}){escalation_note}{fallback_note}"
        top_agent = max(self.shapley_explanation_pct, key=self.shapley_explanation_pct.get)
        return (f"[{self.timestamp_utc}] {self.candidate_id}: HIRE "
                f"(largest factor: {top_agent} at {self.shapley_explanation_pct[top_agent]}%){fallback_note}")


def build_certificate(candidate_id: str, utilities: dict, weights: dict,
                       base_disagreement_points: dict, bargaining_result: dict,
                       escalation_result, shapley_explanation_pct: dict,
                       agent_outputs: dict, agent_statuses: Optional[dict] = None) -> DecisionCertificate:
    """
    Assembles a DecisionCertificate from the pieces the pipeline already
    computes at each stage. Nothing here is re-derived or guessed -- if a
    value isn't available, it's passed through as None/empty rather than
    inferred, so the certificate never states something the pipeline didn't
    actually establish.

    agent_outputs: {"skills": {...contract-shaped dict...}, "experience": {...}, ...}
    escalation_result: an EscalationResult from engine/fairness_escalation.py
                        (or None if escalation wasn't applied to this decision)
    """
    escalation_events = (
        [asdict(e) for e in escalation_result.events] if escalation_result is not None else []
    )
    final_d = (
        escalation_result.disagreement_points if escalation_result is not None else base_disagreement_points
    )

    return DecisionCertificate(
        candidate_id=candidate_id,
        timestamp_utc=datetime.now(timezone.utc).isoformat(),
        decision=bargaining_result["decision"],
        utilities=utilities,
        weights=weights,
        base_disagreement_points=base_disagreement_points,
        final_disagreement_points=final_d,
        escalation_events=escalation_events,
        gains=bargaining_result["gains"],
        non_gaining_agents=[a for a, g in bargaining_result["gains"].items() if g <= 0],
        nash_product=bargaining_result.get("nash_product"),
        shapley_explanation_pct=shapley_explanation_pct,
        agent_rationales={a: out["rationale"] for a, out in agent_outputs.items()},
        agent_flags={a: out["flags"] for a, out in agent_outputs.items()},
        agent_statuses={a: (s.value if hasattr(s, "value") else str(s)) for a, s in (agent_statuses or {}).items()},
    )
