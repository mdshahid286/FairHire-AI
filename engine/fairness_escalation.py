"""
Proxy-triggered disagreement escalation.

MOTIVATION (grounded in a real, current case, not a hypothetical):
Mobley v. Workday alleges Workday's AI screening tools penalized candidates
based on proxies such as unexplained employment gaps -- age/disability-linked
signals standing in for actual merit. The core structural problem: in an
averaging or weighted-sum system, one biased signal just gets diluted by
three "clean" ones and the rejection (or unfair hire) goes through with no
trace of why.

This module closes that specific gap. When the Fairness Agent flags that
another agent's rationale relied on a known proxy pattern (career gap,
institutional prestige, name/dialect-based assumption), this module raises
that decision's disagreement point BEFORE the Nash Bargaining engine runs --
making it harder to hire (or easier to reject) exactly when a proxy-reliance
concern was detected, and logging precisely why. It never modifies the
bargaining formula itself, and never calls an LLM -- it's a deterministic,
auditable pre-processing step that plugs into engine/nash_bargaining.py's
existing disagreement_points input.

OWNERSHIP NOTE: the flag *vocabulary* below should be agreed with Person B
(who owns the Fairness Agent's prompt and flag conventions) -- this module
assumes flags are short snake_case-ish strings and matches on keyword
patterns. If Person B's agent's actual flag strings don't overlap with
these patterns, escalation silently never triggers, so keep this list
synced with the fairness agent's real output vocabulary.
"""

from dataclasses import dataclass, field

# Keyword patterns -> what they indicate. Matching is deliberately simple
# (substring, case-insensitive) so it's transparent and auditable -- no
# hidden model call decides whether a flag "counts".
PROXY_RELIANCE_PATTERNS = {
    "career_gap": ["gap", "employment_gap", "unexplained_gap"],
    "institutional_prestige": ["prestige", "non_elite", "institution_bias"],
    "name_or_dialect": ["name_bias", "dialect", "regional_language", "possible_name_bias"],
}

DEFAULT_ESCALATION_AMOUNT = 0.15  # how much to raise the disagreement point per triggered category
MAX_DISAGREEMENT_POINT = 0.95     # cap so escalation can't push d_i >= 1.0 and make hiring impossible by construction


@dataclass
class EscalationEvent:
    category: str            # which proxy category matched, e.g. "career_gap"
    matched_flag: str        # the actual flag string that triggered it
    agent_escalated: str     # whose disagreement point was raised
    amount: float            # how much it was raised by
    previous_value: float
    new_value: float


@dataclass
class EscalationResult:
    disagreement_points: dict
    events: list = field(default_factory=list)

    @property
    def triggered(self) -> bool:
        return len(self.events) > 0


def escalate_disagreement_points(flags: list, base_disagreement_points: dict,
                                  escalation_agent: str = "fairness",
                                  escalation_amount: float = DEFAULT_ESCALATION_AMOUNT) -> EscalationResult:
    """
    flags: the `flags` list from the Fairness Agent's contract output for this
           candidate (e.g. ["experience_rationale_penalizes_gap_without_cause"]).
    base_disagreement_points: the disagreement_points dict that would otherwise
           be passed straight into nash_bargaining_decision.
    escalation_agent: which agent's disagreement point gets raised when a proxy
           pattern is detected. Defaults to "fairness" itself, since it's the
           agent whose job is to guard against exactly this -- a detected proxy
           concern should make the bargaining harder to pass, not just get
           logged. (Open design question for the team -- could instead target
           the agent whose rationale triggered the flag; documented here as a
           deliberate default, not a hidden assumption.)

    Returns an EscalationResult with the (possibly) adjusted disagreement_points
    dict and a full log of what triggered, so the decision remains auditable.
    """
    if escalation_agent not in base_disagreement_points:
        raise ValueError(f"escalation_agent {escalation_agent!r} not in disagreement_points")

    adjusted = dict(base_disagreement_points)
    events = []

    for flag in flags:
        flag_lower = flag.lower()
        for category, keywords in PROXY_RELIANCE_PATTERNS.items():
            if any(kw in flag_lower for kw in keywords):
                previous = adjusted[escalation_agent]
                new_value = min(previous + escalation_amount, MAX_DISAGREEMENT_POINT)
                adjusted[escalation_agent] = new_value
                events.append(EscalationEvent(
                    category=category,
                    matched_flag=flag,
                    agent_escalated=escalation_agent,
                    amount=new_value - previous,
                    previous_value=previous,
                    new_value=new_value,
                ))
                break  # one category match per flag is enough; don't double count a single flag

    return EscalationResult(disagreement_points=adjusted, events=events)
