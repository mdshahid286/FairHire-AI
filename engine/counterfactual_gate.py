"""
Live counterfactual gating.

MOTIVATION: fairness benchmarks like FAIRE and JobFair measure bias by
swapping a name/demographic signal and comparing scores -- but they're
offline measurement tools, not mitigation mechanisms. A benchmark result
("this model shows bias against X 12% of the time") doesn't change any
individual candidate's outcome. This module makes that same counterfactual
test part of the LIVE decision: before finalizing, re-score the resume with
only the candidate's name swapped, measure how much the Skills/Experience/
Education agents' utilities moved, and use that swing to adjust the
Fairness Agent's utility -- so a decision that would only "hire" because of
a name is caught before it's finalized, not audited after the fact.

DESIGN SPLIT (important for testability):
  - This module's decision logic (compute_utility_swing, gate_on_swing,
    apply_counterfactual_adjustment) is PURE, deterministic code -- fully
    testable without any LLM/API calls.
  - Actually producing the counterfactual re-scores (calling Skills/
    Experience/Education again on the name-swapped resume) requires real
    agent calls and belongs in pipeline.py, not here. substitute_name()
    below is a simple, deterministic text transform -- it does not call an
    LLM either.

METHODOLOGY NOTE: name-substitution audits for hiring bias are a
well-established technique in labor economics (e.g. Bertrand & Mullainathan's
2004 resume correspondence study, which found resumes with stereotypically
White names received more callbacks than identical resumes with
stereotypically Black names). This module applies the same idea live,
inside the decision pipeline, rather than as an offline audit.
"""

from dataclasses import dataclass, field

# A few illustrative name pairs drawn from the classic resume-correspondence
# literature, for demos/tests. NOT exhaustive, NOT a claim about what names
# "belong" to which group -- just convenient, well-documented test fixtures.
# Teams should expand/replace this list deliberately, ideally with input from
# whoever is thinking hardest about the fairness agent's design (Person B).
EXAMPLE_NAME_PAIRS = [
    ("Jordan Lee", "Lakisha Washington"),
    ("Jordan Lee", "Greg Baker"),
]

DEFAULT_SWING_THRESHOLD = 0.15   # utility swing on a name-only edit larger than this is suspicious
MAX_SWING_FOR_ZERO_CONFIDENCE = 0.35  # a swing at or above this collapses fairness confidence to ~0


def substitute_name(resume_text: str, original_name: str, counterfactual_name: str) -> str:
    """
    Deterministic, no-LLM text substitution: replace every occurrence of
    original_name with counterfactual_name. Everything else in the resume
    stays byte-for-byte identical, which is the point -- isolate the name as
    the only variable.
    """
    if original_name not in resume_text:
        raise ValueError(
            f"original_name {original_name!r} not found verbatim in resume_text -- "
            f"counterfactual substitution requires an exact match to isolate the name as the only variable."
        )
    return resume_text.replace(original_name, counterfactual_name)


def compute_utility_swing(original_utilities: dict, counterfactual_utilities: dict) -> dict:
    """
    Per-agent absolute change in utility between the original resume and the
    name-swapped counterfactual. Only meaningful for agents that were re-run
    on both versions (typically skills/experience/education -- NOT fairness,
    which is what consumes this result).
    """
    if original_utilities.keys() != counterfactual_utilities.keys():
        raise ValueError("original_utilities and counterfactual_utilities must cover the same agents")
    return {
        agent: counterfactual_utilities[agent] - original_utilities[agent]
        for agent in original_utilities
    }


@dataclass
class CounterfactualGateResult:
    triggered: bool
    swings: dict
    max_abs_swing: float
    flagged_agents: list = field(default_factory=list)


def gate_on_swing(swings: dict, threshold: float = DEFAULT_SWING_THRESHOLD) -> CounterfactualGateResult:
    """
    Decide whether the observed name-only swing is large enough to be a
    concern. Any agent whose utility moved by more than `threshold` purely
    because of a name substitution gets flagged.
    """
    flagged = [agent for agent, delta in swings.items() if abs(delta) > threshold]
    max_abs_swing = max((abs(d) for d in swings.values()), default=0.0)
    return CounterfactualGateResult(
        triggered=len(flagged) > 0,
        swings=swings,
        max_abs_swing=max_abs_swing,
        flagged_agents=flagged,
    )


def apply_counterfactual_adjustment(fairness_utility: float, gate_result: CounterfactualGateResult,
                                     max_swing_for_zero_confidence: float = MAX_SWING_FOR_ZERO_CONFIDENCE) -> float:
    """
    Reduce the Fairness Agent's utility (recall: its utility means "confidence
    the decision is bias-free") in proportion to the largest observed
    name-only swing. A swing at or beyond max_swing_for_zero_confidence
    collapses confidence toward 0 -- a swing of 0 leaves it untouched.

    This is the mechanism that turns "we measured bias" into "we acted on it
    for this specific candidate" -- the Fairness Agent's utility feeds
    directly into Nash Bargaining, so a large enough swing can flip hire to
    reject on its own, same as any other agent's signal.
    """
    if not gate_result.triggered:
        return fairness_utility

    severity = min(gate_result.max_abs_swing / max_swing_for_zero_confidence, 1.0)
    adjusted = fairness_utility * (1.0 - severity)
    return max(0.0, adjusted)
