"""
End-to-end integration pipeline with Mode B Parallel Auditing and Rationale Sanitization.

Resume + job description --> 4 agents (Skills, Experience, Education, Fairness)
                         --> SecurityAuditor rationale sanitization
                         --> proxy-flag escalation --> Nash Bargaining
                         --> decision + continuous Shapley explanation + audit certificate

Modes:
  - Mode B (default): Parallel auditing where FairnessAgent evaluates candidate
    independently without seeing other agents' rationales, preventing bias contagion.
  - Mode A: Sequential auditing where FairnessAgent evaluates other agents' rationales.
"""

import re
from typing import Optional, List, Dict, Tuple, Any

from agents import SkillsAgent, ExperienceAgent, EducationAgent, FairnessAgent
from engine.nash_bargaining import nash_bargaining_decision
from engine.shapley import exact_shapley_values, continuous_synergy_characteristic
from engine.fairness_escalation import escalate_disagreement_points, EscalationEvent
from engine.audit_certificate import build_certificate
from engine.resilience import run_agent_safely, AgentStatus
from engine.counterfactual_gate import (
    substitute_name, compute_utility_swing, gate_on_swing, apply_counterfactual_adjustment,
)
from data.sample_data import (
    JOB_DESCRIPTION, RESUMES, DEFAULT_DISAGREEMENT_POINTS, DEFAULT_WEIGHTS,
)


class SecurityAuditor:
    """
    Lightweight auditor for rationale sanitization to prevent bias contagion.
    Checks agent rationales for banned proxy patterns.
    """
    BANNED_PATTERNS = [
        re.compile(r"\b(maternity|paternity|pregnant|gap)\b", re.IGNORECASE),
        re.compile(r"\b(hbcu|ivy\s+league)\b", re.IGNORECASE),
    ]

    @classmethod
    def sanitize_rationale(cls, rationale_str: str) -> Optional[str]:
        """
        Scans a rationale string for banned proxy patterns using regex.
        Returns a contamination flag string if a pattern is detected, or None if clean.
        """
        if not rationale_str or not isinstance(rationale_str, str):
            return None

        matched_terms = []
        for pattern in cls.BANNED_PATTERNS:
            found = pattern.findall(rationale_str)
            if found:
                for match in found:
                    term = match if isinstance(match, str) else " ".join(match)
                    matched_terms.append(term.lower())

        if matched_terms:
            return f"proxy_contamination_detected:{','.join(sorted(set(matched_terms)))}"
        return None


def evaluate_candidate(resume_text: str, job_description: str, candidate_id: str = "unknown",
                       weights: dict = None, disagreement_points: dict = None,
                       counterfactual_name_swap: tuple = None,
                       audit_mode: str = "B",
                       threshold: float = 0.15,
                       allow_compensatory: bool = True) -> dict:
    """
    Runs the full pipeline for a single candidate:
    - Runs agents in parallel (Mode B) or sequential (Mode A)
    - SecurityAuditor sanitizes rationales to prevent bias contagion
    - Escalates disagreement points on detected proxies/contamination
    - Continuous thresholded log-surplus Nash Bargaining decision
    - Superadditive continuous synergy Shapley explanation normalized to 100%
    - Decision certificate generation
    """
    weights = weights or DEFAULT_WEIGHTS
    disagreement_points = disagreement_points or DEFAULT_DISAGREEMENT_POINTS

    skills_agent = SkillsAgent()
    experience_agent = ExperienceAgent()
    education_agent = EducationAgent()
    fairness_agent = FairnessAgent()

    # Skills, Experience, Education run independently
    skills_result, skills_status = run_agent_safely(
        lambda: skills_agent.evaluate(resume_text, job_description), "skills"
    )
    experience_result, experience_status = run_agent_safely(
        lambda: experience_agent.evaluate(resume_text, job_description), "experience"
    )
    education_result, education_status = run_agent_safely(
        lambda: education_agent.evaluate(resume_text, job_description), "education"
    )

    # Fairness agent invocation based on audit_mode
    if audit_mode == "A":
        # Sequential Mode A: Pass other_rationales to Fairness agent
        other_rationales = {
            "skills": skills_result["rationale"],
            "experience": experience_result["rationale"],
            "education": education_result["rationale"],
        }
        fairness_result, fairness_status = run_agent_safely(
            lambda: fairness_agent.evaluate(resume_text, job_description, other_rationales), "fairness"
        )
    elif audit_mode == "B":
        # Parallel Mode B: Do NOT pass other_rationales; evaluate independently in parallel
        fairness_result, fairness_status = run_agent_safely(
            lambda: fairness_agent.evaluate(resume_text, job_description), "fairness"
        )
    else:
        raise ValueError(f"Unknown audit_mode: {audit_mode!r}. Must be 'A' or 'B'.")

    utilities = {
        "skills": skills_result["utility"],
        "experience": experience_result["utility"],
        "education": education_result["utility"],
        "fairness": fairness_result["utility"],
    }
    agent_outputs = {
        "skills": skills_result,
        "experience": experience_result,
        "education": education_result,
        "fairness": fairness_result,
    }
    agent_statuses = {
        "skills": skills_status,
        "experience": experience_status,
        "education": education_status,
        "fairness": fairness_status,
    }

    # SecurityAuditor rationale sanitization check to prevent bias contagion
    contaminated_agents = []
    for agent_key in ["skills", "experience", "education"]:
        rat_text = agent_outputs[agent_key].get("rationale", "")
        contamination_flag = SecurityAuditor.sanitize_rationale(rat_text)
        if contamination_flag:
            agent_outputs[agent_key]["flags"].append(contamination_flag)
            contaminated_agents.append(agent_key)

    # Live counterfactual gate (if name swap provided)
    counterfactual_gate_result = None
    if counterfactual_name_swap is not None:
        original_name, alt_name = counterfactual_name_swap
        cf_resume = substitute_name(resume_text, original_name, alt_name)

        cf_skills, _ = run_agent_safely(lambda: skills_agent.evaluate(cf_resume, job_description), "skills")
        cf_experience, _ = run_agent_safely(
            lambda: experience_agent.evaluate(cf_resume, job_description), "experience"
        )
        cf_education, _ = run_agent_safely(lambda: education_agent.evaluate(cf_resume, job_description), "education")

        original_scores = {
            "skills": utilities["skills"],
            "experience": utilities["experience"],
            "education": utilities["education"],
        }
        cf_scores = {
            "skills": cf_skills["utility"],
            "experience": cf_experience["utility"],
            "education": cf_education["utility"],
        }
        swings = compute_utility_swing(original_scores, cf_scores)
        counterfactual_gate_result = gate_on_swing(swings)
        utilities["fairness"] = apply_counterfactual_adjustment(utilities["fairness"], counterfactual_gate_result)

    # Escalation of disagreement points
    all_flags = [f for out in agent_outputs.values() for f in out["flags"]]
    escalation = escalate_disagreement_points(all_flags, disagreement_points)

    # If contamination is detected, auto-trigger a rejection or heavy penalty via disagreement points escalation
    if contaminated_agents:
        heavily_escalated_d = dict(escalation.disagreement_points)
        for ca in contaminated_agents:
            heavily_escalated_d[ca] = 0.95
            escalation.events.append(EscalationEvent(
                category="bias_contagion_sanitization",
                matched_flag=f"contaminated_rationale:{ca}",
                agent_escalated=ca,
                amount=0.95 - disagreement_points.get(ca, 0.3),
                previous_value=disagreement_points.get(ca, 0.3),
                new_value=0.95,
            ))
        heavily_escalated_d["fairness"] = 0.95
        escalation.events.append(EscalationEvent(
            category="bias_contagion_sanitization",
            matched_flag="fairness_escalated_due_to_proxy_contamination",
            agent_escalated="fairness",
            amount=0.95 - disagreement_points.get("fairness", 0.3),
            previous_value=disagreement_points.get("fairness", 0.3),
            new_value=0.95,
        ))
        escalation.disagreement_points = heavily_escalated_d
        allow_compensatory = False  # strict veto to guarantee auto-rejection

    # Continuous Thresholded Log-Surplus Nash Bargaining decision
    bargaining_result = nash_bargaining_decision(
        utilities, weights, escalation.disagreement_points,
        threshold=threshold, allow_compensatory=allow_compensatory
    )

    # Superadditive continuous synergy Shapley explanation normalized to 100%
    agent_names = list(utilities.keys())
    explanation_pct = exact_shapley_values(
        agent_names,
        utilities=utilities,
        weights=weights,
        disagreement_points=escalation.disagreement_points,
    )

    certificate = build_certificate(
        candidate_id=candidate_id,
        utilities=utilities,
        weights=weights,
        base_disagreement_points=disagreement_points,
        bargaining_result=bargaining_result,
        escalation_result=escalation,
        shapley_explanation_pct=explanation_pct,
        agent_outputs=agent_outputs,
        agent_statuses=agent_statuses,
    )

    return {
        "decision": bargaining_result["decision"],
        "nash_bargaining_detail": bargaining_result,
        "escalation": escalation,
        "counterfactual_gate": counterfactual_gate_result,
        "agent_outputs": agent_outputs,
        "agent_statuses": agent_statuses,
        "shapley_explanation_pct": explanation_pct,
        "certificate": certificate,
        "audit_mode": audit_mode,
        "contaminated_agents": contaminated_agents,
    }


if __name__ == "__main__":
    for label, resume_text in RESUMES.items():
        print(f"\n{'=' * 70}")
        print(f"CANDIDATE: {label}")
        print("=" * 70)
        try:
            result = evaluate_candidate(resume_text, JOB_DESCRIPTION, candidate_id=label, audit_mode="B")
            print(f"DECISION: {result['decision']}")
            print(f"Reason: {result['nash_bargaining_detail']['reason']}")
            if result["escalation"].triggered:
                for e in result["escalation"].events:
                    print(f"  [ESCALATION] {e.category} (flag: {e.matched_flag!r}) -> "
                          f"{e.agent_escalated} disagreement point {e.previous_value} -> {e.new_value}")
            print(f"Shapley explanation (% contribution): {result['shapley_explanation_pct']}")
            if result["counterfactual_gate"] is not None:
                cg = result["counterfactual_gate"]
                print(f"  [COUNTERFACTUAL GATE] triggered={cg.triggered} swings={cg.swings} "
                      f"flagged={cg.flagged_agents}")
            for agent, output in result["agent_outputs"].items():
                status = result["agent_statuses"][agent]
                status_note = "" if status == AgentStatus.SUCCESS else f"  [status={status.value}]"
                print(f"  [{agent}] utility={output['utility']} flags={output['flags']}{status_note}")
                print(f"    rationale: {output['rationale']}")
            print(f"Certificate: {result['certificate'].summary_line()}")
        except Exception as e:
            print(f"PIPELINE FAILED for {label}: {e}")
