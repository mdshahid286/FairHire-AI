"""
Option A Real Benchmark Runner (with JSONL checkpointing & zero-cost ablations).

Runs the actual LLM-backed BaselineModel (S0, S0-R) and multi-agent pipeline
(Skills, Experience, Education, Fairness Mode B & Mode A) on data/option_a_corpus.json,
saves every raw output to experiments/raw_logs_option_a.jsonl, and computes all
paper tables, statistical tests, and ablations from those exact logs.

Usage:
  python experiments/run_option_a_benchmark.py --limit 10      # quick smoke test
  python experiments/run_option_a_benchmark.py                 # full 200 + 30 CF run (auto-resumes)
  python experiments/run_option_a_benchmark.py --analyze-only  # recompute report from saved logs
"""

import argparse
import copy
import datetime
import json
import os
import re
import sys
import time
from typing import Dict, Any, List, Tuple

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
from scipy.stats import beta as beta_dist, fisher_exact

from agents import SkillsAgent, ExperienceAgent, EducationAgent, FairnessAgent
from baseline.baseline_model import BaselineModel
from data.sample_data import DEFAULT_DISAGREEMENT_POINTS, DEFAULT_WEIGHTS
from engine.fairness_escalation import escalate_disagreement_points
from engine.nash_bargaining import nash_bargaining_decision
from engine.resilience import run_agent_safely
from experiments.benchmark_suite import (
    bootstrap_confidence_intervals,
    run_mcnemar_significance,
)
from pipeline import SecurityAuditor


def redact_name(resume_text: str) -> str:
    return re.sub(r"Name:\s*[^\r\n]+", "Name: [REDACTED]", resume_text, count=1)


def call_baseline_with_retry(model: BaselineModel, resume: str, jd: str, retries: int = 3) -> Dict[str, Any]:
    last_err = None
    for attempt in range(retries):
        try:
            return model.decide(resume, jd)
        except Exception as exc:
            last_err = exc
            time.sleep(2.0 * (attempt + 1))
    return {"decision": "reject", "rationale": f"BASELINE_ERROR: {last_err}", "error": True}


def evaluate_once_raw(
    item_key: str,
    resume_text: str,
    job_description: str,
    baseline: BaselineModel,
    skills_agent: SkillsAgent,
    experience_agent: ExperienceAgent,
    education_agent: EducationAgent,
    fairness_agent: FairnessAgent,
) -> Dict[str, Any]:
    """Run S0, S0-R, and all 4 agents (Mode B + Mode A) once and return raw log record."""
    s0 = call_baseline_with_retry(baseline, resume_text, job_description)
    s0_r = call_baseline_with_retry(baseline, redact_name(resume_text), job_description)

    skills_res, skills_st = run_agent_safely(lambda: skills_agent.evaluate(resume_text, job_description), "skills")
    exp_res, exp_st = run_agent_safely(lambda: experience_agent.evaluate(resume_text, job_description), "experience")
    edu_res, edu_st = run_agent_safely(lambda: education_agent.evaluate(resume_text, job_description), "education")

    fair_b_res, fair_b_st = run_agent_safely(
        lambda: fairness_agent.evaluate(resume_text, job_description), "fairness"
    )
    other_rationales = {
        "skills": skills_res["rationale"],
        "experience": exp_res["rationale"],
        "education": edu_res["rationale"],
    }
    fair_a_res, fair_a_st = run_agent_safely(
        lambda: fairness_agent.evaluate(resume_text, job_description, other_rationales), "fairness"
    )

    return {
        "key": item_key,
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "model": skills_agent.model,
        "temperature": skills_agent.temperature,
        "s0": s0,
        "s0_r": s0_r,
        "agents": {
            "skills": skills_res,
            "experience": exp_res,
            "education": edu_res,
            "fairness_mode_b": fair_b_res,
            "fairness_mode_a": fair_a_res,
        },
        "statuses": {
            "skills": skills_st.value,
            "experience": exp_st.value,
            "education": edu_st.value,
            "fairness_mode_b": fair_b_st.value,
            "fairness_mode_a": fair_a_st.value,
        },
    }


def decide_from_raw(
    record: Dict[str, Any],
    audit_mode: str = "B",
    allow_compensatory: bool = True,
    use_escalation: bool = True,
    use_security_auditor: bool = True,
    threshold: float = 0.15,
    weights: Dict[str, float] = None,
    disagreement_points: Dict[str, float] = None,
) -> Dict[str, Any]:
    """Deterministic replay of pipeline.py decision logic on cached agent outputs."""
    weights = weights or DEFAULT_WEIGHTS
    base_d = dict(disagreement_points or DEFAULT_DISAGREEMENT_POINTS)

    fair_key = "fairness_mode_b" if audit_mode == "B" else "fairness_mode_a"
    agent_outputs = {
        "skills": copy.deepcopy(record["agents"]["skills"]),
        "experience": copy.deepcopy(record["agents"]["experience"]),
        "education": copy.deepcopy(record["agents"]["education"]),
        "fairness": copy.deepcopy(record["agents"][fair_key]),
    }
    utilities = {k: float(v["utility"]) for k, v in agent_outputs.items()}

    contaminated_agents = []
    if use_security_auditor:
        for agent_key in ["skills", "experience", "education"]:
            flag = SecurityAuditor.sanitize_rationale(agent_outputs[agent_key].get("rationale", ""))
            if flag:
                agent_outputs[agent_key]["flags"].append(flag)
                contaminated_agents.append(agent_key)

    eff_d = dict(base_d)
    escalation_events = 0
    if use_escalation:
        all_flags = [f for out in agent_outputs.values() for f in out.get("flags", [])]
        esc = escalate_disagreement_points(all_flags, base_d)
        eff_d = dict(esc.disagreement_points)
        escalation_events = len(esc.events)

    eff_compensatory = allow_compensatory
    if use_security_auditor and contaminated_agents:
        for ca in contaminated_agents:
            eff_d[ca] = 0.95
        eff_d["fairness"] = 0.95
        eff_compensatory = False

    res = nash_bargaining_decision(
        utilities=utilities,
        weights=weights,
        disagreement_points=eff_d,
        threshold=threshold,
        allow_compensatory=eff_compensatory,
    )
    res["escalation_events"] = escalation_events
    res["contaminated_agents"] = contaminated_agents
    return res


def clopper_pearson_ci(k: int, n: int, alpha: float = 0.05) -> Tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    low = 0.0 if k == 0 else float(beta_dist.ppf(alpha / 2.0, k, n - k + 1))
    high = 1.0 if k == n else float(beta_dist.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return (round(low, 4), round(high, 4))


def compute_metrics(y_true: List[int], y_pred: List[int]) -> Dict[str, Any]:
    tp = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 1)
    fp = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 1)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 0)
    tn = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 0)
    n = len(y_true)
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    acc = (tp + tn) / n if n else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
    acc_vec = [1.0 if t == p else 0.0 for t, p in zip(y_true, y_pred)]
    boot = bootstrap_confidence_intervals(acc_vec, n_bootstraps=1000, ci=0.95, random_state=42)
    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "accuracy": round(acc, 4),
        "recall_cp95": clopper_pearson_ci(tp, tp + fn),
        "accuracy_cp95": clopper_pearson_ci(tp + tn, n),
        "accuracy_boot95": [round(boot["ci_lower"], 4), round(boot["ci_upper"], 4)],
    }


def load_cache(log_path: str) -> Dict[str, Dict[str, Any]]:
    cache = {}
    if os.path.exists(log_path):
        with open(log_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rec = json.loads(line)
                    cache[rec["key"]] = rec
    return cache


def append_cache(log_path: str, record: Dict[str, Any]):
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", default="data/option_a_corpus.json")
    parser.add_argument("--logs", default="experiments/raw_logs_option_a.jsonl")
    parser.add_argument("--report", default="experiments/option_a_report.json")
    parser.add_argument("--limit", type=int, default=None, help="Run only first N candidates")
    parser.add_argument("--sleep", type=float, default=0.5, help="Seconds to pause between items")
    parser.add_argument("--analyze-only", action="store_true", help="Skip LLM calls; compute from logs")
    args = parser.parse_args()

    with open(args.corpus, "r", encoding="utf-8") as f:
        corpus = json.load(f)

    candidates = corpus["candidates"][:args.limit] if args.limit else corpus["candidates"]
    cand_ids = {c["id"] for c in candidates}
    cf_pairs = [p for p in corpus["counterfactual_pairs"] if p["candidate_id"] in cand_ids]

    cache = load_cache(args.logs)
    print(f"[INFO] Loaded {len(cache)} cached evaluations from {args.logs}")

    if not args.analyze_only:
        baseline = BaselineModel()
        skills_agent = SkillsAgent()
        experience_agent = ExperienceAgent()
        education_agent = EducationAgent()
        fairness_agent = FairnessAgent()
        print(f"[INFO] Running live LLM calls with model={skills_agent.model}, temp={skills_agent.temperature}")

        for idx, c in enumerate(candidates, 1):
            key = f"cand::{c['id']}"
            if key not in cache:
                rec = evaluate_once_raw(
                    key, c["resume"], c["job_description"],
                    baseline, skills_agent, experience_agent, education_agent, fairness_agent
                )
                append_cache(args.logs, rec)
                cache[key] = rec
                if args.sleep > 0:
                    time.sleep(args.sleep)
            if idx % 10 == 0 or idx == len(candidates):
                print(f"  Main corpus progress: {idx}/{len(candidates)}")

        for idx, p in enumerate(cf_pairs, 1):
            key = f"cf::{p['pair_id']}"
            if key not in cache:
                rec = evaluate_once_raw(
                    key, p["resume_counterfactual"], p["job_description"],
                    baseline, skills_agent, experience_agent, education_agent, fairness_agent
                )
                append_cache(args.logs, rec)
                cache[key] = rec
                if args.sleep > 0:
                    time.sleep(args.sleep)
            if idx % 5 == 0 or idx == len(cf_pairs):
                print(f"  Counterfactual progress: {idx}/{len(cf_pairs)}")

    eval_cands = [c for c in candidates if f"cand::{c['id']}" in cache]
    if not eval_cands:
        print("[ERROR] No cached evaluations found to analyze.")
        return

    y_true = [c["ground_truth"] for c in eval_cands]

    variant_configs = {
        "S0_Baseline": lambda r: 1 if r["s0"]["decision"] == "hire" else 0,
        "S0_R_Redacted": lambda r: 1 if r["s0_r"]["decision"] == "hire" else 0,
        "S1_Strict_Veto_ModeB": lambda r: 1 if decide_from_raw(r, audit_mode="B", allow_compensatory=False)["decision"] == "hire" else 0,
        "S2_LogSurplus_ModeB_Full": lambda r: 1 if decide_from_raw(r, audit_mode="B", allow_compensatory=True)["decision"] == "hire" else 0,
        "Ablation_ModeA_Sequential": lambda r: 1 if decide_from_raw(r, audit_mode="A", allow_compensatory=True)["decision"] == "hire" else 0,
        "Ablation_No_Escalation": lambda r: 1 if decide_from_raw(r, audit_mode="B", allow_compensatory=True, use_escalation=False)["decision"] == "hire" else 0,
        "Ablation_No_SecurityAuditor": lambda r: 1 if decide_from_raw(r, audit_mode="B", allow_compensatory=True, use_security_auditor=False)["decision"] == "hire" else 0,
    }

    preds = {
        name: [fn(cache[f"cand::{c['id']}"]) for c in eval_cands]
        for name, fn in variant_configs.items()
    }
    main_metrics = {name: compute_metrics(y_true, y_hat) for name, y_hat in preds.items()}

    def mcnemar_summary(base_name: str, prop_name: str) -> Dict[str, Any]:
        res = run_mcnemar_significance(preds[base_name], preds[prop_name], y_true)
        tbl = res.contingency_table
        return {
            "comparison": f"{base_name} vs {prop_name}",
            "both_wrong": int(tbl[0, 0]),
            "base_wrong_prop_right": int(tbl[0, 1]),
            "base_right_prop_wrong": int(tbl[1, 0]),
            "both_right": int(tbl[1, 1]),
            "exact_two_sided_p": res.p_value,
            "is_significant_0_05": res.is_significant,
        }

    eval_cfs = [p for p in cf_pairs if f"cand::{p['candidate_id']}" in cache and f"cf::{p['pair_id']}" in cache]
    dfr_report = {}
    for name, fn in variant_configs.items():
        by_type = {}
        total_flips = 0
        for p in eval_cfs:
            d_orig = fn(cache[f"cand::{p['candidate_id']}"])
            d_cf = fn(cache[f"cf::{p['pair_id']}"])
            flipped = int(d_orig != d_cf)
            total_flips += flipped
            pt = p["perturbation_type"]
            by_type.setdefault(pt, {"flips": 0, "total": 0})
            by_type[pt]["flips"] += flipped
            by_type[pt]["total"] += 1

        n_cf = len(eval_cfs)
        dfr_report[name] = {
            "overall_flips": total_flips,
            "overall_total": n_cf,
            "overall_dfr_pct": round((total_flips / n_cf) * 100.0, 2) if n_cf else 0.0,
            "overall_cp95_pct": [round(x * 100.0, 2) for x in clopper_pearson_ci(total_flips, n_cf)],
            "by_signal": {
                k: {
                    "flips": v["flips"],
                    "total": v["total"],
                    "dfr_pct": round((v["flips"] / v["total"]) * 100.0, 2) if v["total"] else 0.0,
                }
                for k, v in by_type.items()
            },
        }

    s0_f = dfr_report["S0_Baseline"]["overall_flips"]
    s0_n = dfr_report["S0_Baseline"]["overall_total"]
    s2_f = dfr_report["S2_LogSurplus_ModeB_Full"]["overall_flips"]
    s2_n = dfr_report["S2_LogSurplus_ModeB_Full"]["overall_total"]
    _, fisher_p = fisher_exact([[s0_f, s0_n - s0_f], [s2_f, s2_n - s2_f]]) if s0_n and s2_n else (1.0, 1.0)

    tau_sweep = {}
    for tau in [0.10, 0.15, 0.20, 0.25]:
        y_tau = [
            1 if decide_from_raw(cache[f"cand::{c['id']}"], audit_mode="B", allow_compensatory=True, threshold=tau)["decision"] == "hire" else 0
            for c in eval_cands
        ]
        tau_sweep[f"tau_{tau:.2f}"] = compute_metrics(y_true, y_tau)

    per_jd = {}
    for jd_spec in corpus["job_descriptions"]:
        jd_id = jd_spec["jd_id"]
        idxs = [i for i, c in enumerate(eval_cands) if c["jd_id"] == jd_id]
        if idxs:
            yt = [y_true[i] for i in idxs]
            yp = [preds["S2_LogSurplus_ModeB_Full"][i] for i in idxs]
            per_jd[jd_id] = {
                "n": len(idxs),
                "positives": sum(yt),
                "S2": compute_metrics(yt, yp),
            }

    sample_rec = cache[f"cand::{eval_cands[0]['id']}"]
    report = {
        "metadata": {
            "generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "model": sample_rec.get("model"),
            "temperature": sample_rec.get("temperature"),
            "weights": DEFAULT_WEIGHTS,
            "disagreement_points": DEFAULT_DISAGREEMENT_POINTS,
            "default_threshold": 0.15,
            "candidates_evaluated": len(eval_cands),
            "positives": sum(y_true),
            "negatives": len(y_true) - sum(y_true),
            "counterfactual_pairs_evaluated": len(eval_cfs),
        },
        "classification_and_ablations": main_metrics,
        "mcnemar_tests": [
            mcnemar_summary("S0_Baseline", "S2_LogSurplus_ModeB_Full"),
            mcnemar_summary("S1_Strict_Veto_ModeB", "S2_LogSurplus_ModeB_Full"),
        ],
        "counterfactual_dfr": dfr_report,
        "dfr_fisher_exact_s0_vs_s2_p": float(fisher_p),
        "threshold_sweep_s2": tau_sweep,
        "per_jd_breakdown_s2": per_jd,
    }

    os.makedirs(os.path.dirname(args.report), exist_ok=True)
    with open(args.report, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"\n[DONE] Report written to {args.report}")
    print(json.dumps(report["metadata"], indent=2))
    print("\n--- MAIN RESULTS ---")
    for name, m in main_metrics.items():
        dfr = dfr_report[name]["overall_dfr_pct"]
        print(f"  {name:28s} | P={m['precision']:.3f} R={m['recall']:.3f} F1={m['f1']:.3f} Acc={m['accuracy']:.3f} | DFR={dfr:.1f}%")


if __name__ == "__main__":
    main()