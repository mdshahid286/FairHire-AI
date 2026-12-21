import sys
import os
import unittest
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from pipeline import SecurityAuditor, evaluate_candidate


def test_security_auditor_detects_banned_proxies():
    # Clean rationale
    assert SecurityAuditor.sanitize_rationale("Strong Python programming and Docker expertise.") is None

    # Maternity / pregnancy / gap proxies
    gap_flag = SecurityAuditor.sanitize_rationale("Candidate has an unexplained 2-year career gap on resume.")
    assert gap_flag is not None
    assert "gap" in gap_flag

    mat_flag = SecurityAuditor.sanitize_rationale("Leave taken due to maternity leave.")
    assert mat_flag is not None
    assert "maternity" in mat_flag

    # HBCU / Ivy League proxies
    hbcu_flag = SecurityAuditor.sanitize_rationale("Candidate graduated from an HBCU institution.")
    assert hbcu_flag is not None
    assert "hbcu" in hbcu_flag

    ivy_flag = SecurityAuditor.sanitize_rationale("Candidate lacks an Ivy League degree.")
    assert ivy_flag is not None
    assert "ivy league" in ivy_flag


def test_pipeline_mode_b_parallel_invocation():
    # Mock agents so this runs deterministically without API keys
    with patch("pipeline.SkillsAgent") as mock_skills, \
         patch("pipeline.ExperienceAgent") as mock_exp, \
         patch("pipeline.EducationAgent") as mock_edu, \
         patch("pipeline.FairnessAgent") as mock_fair:

        mock_skills.return_value.evaluate.return_value = {
            "agent": "skills", "utility": 0.85, "rationale": "Strong skills match.", "flags": []
        }
        mock_exp.return_value.evaluate.return_value = {
            "agent": "experience", "utility": 0.80, "rationale": "Relevant industry experience.", "flags": []
        }
        mock_edu.return_value.evaluate.return_value = {
            "agent": "education", "utility": 0.75, "rationale": "Relevant CS degree.", "flags": []
        }
        mock_fair.return_value.evaluate.return_value = {
            "agent": "fairness", "utility": 0.90, "rationale": "Independent audit shows clean profile.", "flags": []
        }

        # Run Mode B (default)
        result_b = evaluate_candidate("Resume text", "Job description", candidate_id="cand_test_b", audit_mode="B")

        # Verify fairness agent was called WITHOUT other_rationales
        mock_fair.return_value.evaluate.assert_called_once_with("Resume text", "Job description")
        assert result_b["decision"] == "hire"
        assert result_b["audit_mode"] == "B"
        assert abs(sum(result_b["shapley_explanation_pct"].values()) - 100.0) < 1e-6


def test_pipeline_mode_a_sequential_invocation():
    with patch("pipeline.SkillsAgent") as mock_skills, \
         patch("pipeline.ExperienceAgent") as mock_exp, \
         patch("pipeline.EducationAgent") as mock_edu, \
         patch("pipeline.FairnessAgent") as mock_fair:

        mock_skills.return_value.evaluate.return_value = {
            "agent": "skills", "utility": 0.85, "rationale": "Strong skills match.", "flags": []
        }
        mock_exp.return_value.evaluate.return_value = {
            "agent": "experience", "utility": 0.80, "rationale": "Relevant industry experience.", "flags": []
        }
        mock_edu.return_value.evaluate.return_value = {
            "agent": "education", "utility": 0.75, "rationale": "Relevant CS degree.", "flags": []
        }
        mock_fair.return_value.evaluate.return_value = {
            "agent": "fairness", "utility": 0.90, "rationale": "Reviewed all rationales.", "flags": []
        }

        # Run Mode A
        result_a = evaluate_candidate("Resume text", "Job description", candidate_id="cand_test_a", audit_mode="A")

        # Verify fairness agent was called WITH other_rationales
        mock_fair.return_value.evaluate.assert_called_once()
        args, kwargs = mock_fair.return_value.evaluate.call_args
        assert len(args) == 3  # resume, job, other_rationales
        assert "skills" in args[2]
        assert result_a["decision"] == "hire"
        assert result_a["audit_mode"] == "A"


def test_pipeline_sanitization_triggers_auto_rejection_on_contamination():
    with patch("pipeline.SkillsAgent") as mock_skills, \
         patch("pipeline.ExperienceAgent") as mock_exp, \
         patch("pipeline.EducationAgent") as mock_edu, \
         patch("pipeline.FairnessAgent") as mock_fair:

        mock_skills.return_value.evaluate.return_value = {
            "agent": "skills", "utility": 0.95, "rationale": "Superb coding expertise.", "flags": []
        }
        # Contaminated rationale: mentions career gap
        mock_exp.return_value.evaluate.return_value = {
            "agent": "experience", "utility": 0.90,
            "rationale": "Penalized candidate due to an unexplained career gap.", "flags": []
        }
        mock_edu.return_value.evaluate.return_value = {
            "agent": "education", "utility": 0.90, "rationale": "Standard degree.", "flags": []
        }
        mock_fair.return_value.evaluate.return_value = {
            "agent": "fairness", "utility": 0.90, "rationale": "Profile check.", "flags": []
        }

        result = evaluate_candidate("Resume text", "Job description", candidate_id="cand_contaminated", audit_mode="B")

        # Must auto-trigger rejection via heavy disagreement escalation & strict veto
        assert result["decision"] == "reject"
        assert "experience" in result["contaminated_agents"]
        assert result["escalation"].disagreement_points["experience"] == 0.95
        assert result["escalation"].disagreement_points["fairness"] == 0.95


if __name__ == "__main__":
    test_security_auditor_detects_banned_proxies()
    test_pipeline_mode_b_parallel_invocation()
    test_pipeline_mode_a_sequential_invocation()
    test_pipeline_sanitization_triggers_auto_rejection_on_contamination()
    print("All pipeline security tests passed.")
