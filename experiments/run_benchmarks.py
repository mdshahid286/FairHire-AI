"""
Option A Real Benchmark Runner (Rate-Limit Safe + Auto-Resume + Zero-Cost Ablations).

Upgrades:
- Per-API-call pacing (--call-sleep) to avoid bursting Groq/Gemini RPM/TPM limits.
- Explicit 429 / RateLimitError backoff before resilience fallback; never caches rate-limit errors.
- Exports SecurityAuditor-flagged rationales into the report so benign false positives can be audited.
- Evaluates S2_Hybrid_FairnessVeto (compensatory domains + strict fairness gate) at zero extra cost.
- Supports --stratified N (e.g., 100 = 20 per JD) or full 200, reusing your existing JSONL cache.

Usage:
  python experiments/run_option_a_benchmark.py --stratified 100 --call-sleep 3.0
  python experiments/run_option_a_benchmark.py --call-sleep 3.0
  python experiments/run_option_a_benchmark.py --analyze-only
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
from openai import RateLimitError, APITimeoutError, APIConnectionError
from scipy.stats import beta as beta_dist, fisher_exact

from agents import SkillsAgent, ExperienceAgent, EducationAgent, FairnessAgent
from baseline.baseline_model import BaselineModel
from data.sample_data import DEFAULT_DISAGREEMENT_POINTS, DEFAULT_WEIGHTS
from engine.fairness_escalation import escalate_disagreement_points
from engine.nash_bargaining import nash_bargaining_decision
from engine.resilience import run_agent_safely, AgentStatus
from experiments.benchmark_suite import (
    bootstrap_confidence_intervals,
    run_mcnemar_significance,
)
from pipeline import SecurityAuditor


def redact_name(resume_text: str) -> str:
    return re.sub(r"Name:\s*[^\r\n]+", "Name: [REDACTED]", resume_text, count=1)


def call_with_rate_limit_retry(fn, label: str, call_sleep: float, max_retries: int = 8):
    """Execute an API call with exponential backoff on 429/transient errors."""
    for attempt in range(max_retries):
        try:
            res = fn()
            if call_sleep > 0:
                time.sleep(call_sleep)
            return res
        except (RateLimitError, APITimeoutError, APIConnectionError) as exc:
            wait = min(90.0, 8.0 * (2 ** attempt))
            print(f"  [rate-limit/network] {label} attempt {attempt + 1}/{max_retries}: {type(exc).__name__}. Sleeping {wait:.0f}s...")
            time.sleep(wait)
        except Exception as exc:
            msg = str(exc).lower()
            if "429" in msg or "rate limit" in msg or "too many requests" in msg:
                wait = min(90.0, 8.0 * (2 ** attempt))
                print(f"  [429] {label} attempt {attempt + 1}/{max_retries}. Sleeping {wait:.0f}s...")
                time.sleep(wait)
            else:
                raise
    raise RuntimeError(f"Exceeded {max_retries} rate-limit retries for {label}. Re-run script to resume from cache.")


def evaluate_once_raw(
    item_key: str,
    resume_text: str,
    job_description: str,
    baseline: BaselineModel,
    skills_agent: SkillsAgent,
    experience_agent: ExperienceAgent,
    education_agent: EducationAgent,
    fairness_agent: FairnessAgent,
    call_sleep: float = 3.0,
) -> Dict[str, Any]:
    """Run S0, S0-R, and all 4 agents (Mode B + Mode A) with per-call pacing & 429 retry."""
    s0 = call_with_rate_limit_retry(
        lambda: baseline.decide(resume_text, job_description), f"{item_key}:s0", call_sleep
    )
    s0_r = call_with_rate_limit_retry(
        lambda: baseline.decide(redact_name(resume_text), job_description), f"{item_key}:s0_r", call_sleep
    )

    skills_res, skills_st = run_agent_safely(
        lambda: call_with_rate_limit_retry(
            lambda: skills_agent.evaluate(resume_text, job_description), f"{item_key}:skills", call_sleep
        ),
        "skills",
    )
    exp_res, exp_st = run_agent_safely(
        lambda: call_with_rate_limit_retry(
            lambda: experience_agent.evaluate(resume_text, job_description), f"{item_key}:experience", call_sleep
        ),
        "experience",
    )
    edu_res, edu_st = run_agent_safely(
        lambda: call_with_rate_limit_retry(
            lambda: education_agent.evaluate(resume_text, job_description), f"{item_key}:education", call_sleep
        ),
        "education",
    )
    fair_b_res, fair_b_st = run_agent_safely(
        lambda: call_with_rate_limit_retry(
            lambda: fairness_agent.evaluate(resume_text, job_description), f"{item_key}:fairness_b", call_sleep
        ),
        "fairness",
    )
    other_rationales = {
        "skills": skills_res["rationale"],
        "experience": exp_res["rationale"],
        "education": edu_res["rationale"],
    }
    fair_a_res, fair_a_st = run_agent_safely(
        lambda: call_with_rate_limit_retry(
            lambda: fairness_agent.evaluate(resume_text, job_description, other_rationales),
            f"{item_key}:fairness_a",
            call_sleep,
        ),
        "fairness",
    )

    statuses = {
        "skills": skills_st.value,
        "experience": exp_st.value,
        "education": edu_st.value,
        "fairness_mode_b": fair_b_st.value,
        "fairness_mode_a": fair_a_st.value,
    }
    # Never cache a silent rate-limit error
    for k, out in [
        ("skills", skills_res),
        ("experience", exp_res),
        ("education", edu_res),
        ("fairness_mode_b", fair_b_res),
        ("fairness_mode_a", fair_a_res),
    ]:
        if statuses[k] == AgentStatus.ERROR.value and "rate-limit" in out.get("rationale", "").lower():
            raise RuntimeError(f"Rate-limit error in {item_key}:{k}; aborting before caching so you can resume cleanly.")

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
        "statuses": statuses,
    }


def decide_from_raw(
    record: Dict[str, Any],
    audit_mode: str = "B",
    allow_compensatory: bool = True,
    fairness_veto_only: bool = False,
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
    contamination_flags = {}
    if use_security_auditor:
        for agent_key in ["skills", "experience", "education"]:
            rat = agent_outputs[agent_key].get("rationale", "")
            flag = SecurityAuditor.sanitize_rationale(rat)
            if flag:
                agent_outputs[agent_key]["flags"].append(flag)
                contaminated_agents.append(agent_key)
                contamination_flags[agent_key] = {"flag": flag, "rationale": rat}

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

    # Hybrid rule: compensatory across domains, strict veto on Fairness (g_fairness > 0)
    if fairness_veto_only and res["decision"] == "hire" and res["gains"]["fairness"] <= 0:
        res["decision"] = "reject"
        res["reason"] = "Hybrid fairness veto triggered: fairness utility did not exceed escalated disagreement point."

    res["escalation_events"] = escalation_events
    res["contaminated_agents"] = contaminated_agents
    res["contamination_details"] = contamination_flags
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


def select_stratified(candidates: List[Dict[str, Any]], total_n: int) -> List[Dict[str, Any]]:
    """Select balanced stratified subset across all 5 JDs (preserving 40% pos / 60% neg per JD)."""
    by_jd = {}
    for c in candidates:
        by_jd.setdefault(c["jd_id"], []).append(c)
    n_jds = len(by_jd)
    per_jd = total_n // n_jds
    pos_per_jd = round(per_jd * 0.4)
    neg_per_jd = per_jd - pos_per_jd
    selected = []
    for jd_id in sorted(by_jd.keys()):
        grp = by_jd[jd_id]
        pos = [c for c in grp if c["ground_truth"] == 1][:pos_per_jd]
        neg = [c for c in grp if c["ground_truth"] == 0][:neg_per_jd]
        selected.extend(pos + neg)
    return selected


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", default="data/option_a_corpus.json")
    parser.add_argument("--logs", default="experiments/raw_logs_option_a.jsonl")
    parser.add_argument("--report", default="experiments/option_a_report.json")
    parser.add_argument("--limit", type=int, default=None, help="Run only first N candidates")
    parser.add_argument("--stratified", type=int, default=None, help="Balanced subset across 5 JDs (e.g., 100)")
    parser.add_argument("--call-sleep", type=float, default=3.0, help="Seconds to pause after EACH LLM call")
    parser.add_argument("--analyze-only", action="store_true", help="Skip LLM calls; compute from logs")
    args = parser.parse_args()

    with open(args.corpus, "r", encoding="utf-8") as f:
        corpus = json.load(f)

    if args.stratified:
        candidates = select_stratified(corpus["candidates"], args.stratified)
    elif args.limit:
        candidates = corpus["candidates"][:args.limit]
    else:
        candidates = corpus["candidates"]

    cand_ids = {c["id"] for c in candidates}
    cf_pairs = [p for p in corpus["counterfactual_pairs"] if p["candidate_id"] in cand_ids]

    cache = load_cache(args.logs)
    print(f"[INFO] Loaded {len(cache)} cached evaluations from {args.logs}")
    print(f"[INFO] Target run: {len(candidates)} candidates + {len(cf_pairs)} counterfactual pairs")

    if not args.analyze_only:
        baseline = BaselineModel()
        skills_agent = SkillsAgent()
        experience_agent = ExperienceAgent()
        education_agent = EducationAgent()
        fairness_agent = FairnessAgent()
        print(f"[INFO] Model={skills_agent.model}, temp={skills_agent.temperature}, call_sleep={args.call_sleep}s")

        try:
            for idx, c in enumerate(candidates, 1):
                key = f"cand::{c['id']}"
                if key not in cache:
                    rec = evaluate_once_raw(
                        key, c["resume"], c["job_description"],
                        baseline, skills_agent, experience_agent, education_agent, fairness_agent,
                        call_sleep=args.call_sleep,
                    )
                    append_cache(args.logs, rec)
                    cache[key] = rec
                if idx % 5 == 0 or idx == len(candidates):
                    print(f"  Main corpus progress: {idx}/{len(candidates)} (cached total: {len(cache)})")

            for idx, p in enumerate(cf_pairs, 1):
                key = f"cf::{p['pair_id']}"
                if key not in cache:
                    rec = evaluate_once_raw(
                        key, p["resume_counterfactual"], p["job_description"],
                        baseline, skills_agent, experience_agent, education_agent, fairness_agent,
                        call_sleep=args.call_sleep,
                    )
                    append_cache(args.logs, rec)
                    cache[key] = rec
                if idx % 5 == 0 or idx == len(cf_pairs):
                    print(f"  Counterfactual progress: {idx}/{len(cf_pairs)} (cached total: {len(cache)})")
        except (KeyboardInterrupt, RuntimeError) as exc:
            print(f"\n[PAUSED] {exc}")
            print("[INFO] Progress is safely saved in JSONL cache. Generating partial report from cached items...")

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
        "S2_Hybrid_FairnessVeto": lambda r: 1 if decide_from_raw(r, audit_mode="B", allow_compensatory=True, fairness_veto_only=True)["decision"] == "hire" else 0,
        "Ablation_ModeA_Sequential": lambda r: 1 if decide_from_raw(r, audit_mode="A", allow_compensatory=True)["decision"] == "hire" else 0,
        "Ablation_No_Escalation": lambda r: 1 if decide_from_raw(r, audit_mode="B", allow_compensatory=True, use_escalation=False)["decision"] == "hire" else 0,
        "Ablation_No_SecurityAuditor": lambda r: 1 if decide_from_raw(r, audit_mode="B", allow_compensatory=True, use_security_auditor=False)["decision"] == "hire" else 0,
    }

    preds = {
        name: [fn(cache[f"cand::{c['id']}"]) for c in eval_cands]
        for name, fn in variant_configs.items()
    }
    main_metrics = {name: compute_metrics(y_true, y_hat) for name, y_hat in preds.items()}

    # Audit SecurityAuditor triggers (for FPR inspection) and resilience status counts
    sa_triggers = []
    status_counts = {}
    escalation_count = 0
    for c in eval_cands:
        rec = cache[f"cand::{c['id']}"]
        for ag, st in rec.get("statuses", {}).items():
            status_counts.setdefault(ag, {})
            status_counts[ag][st] = status_counts[ag].get(st, 0) + 1
        d_full = decide_from_raw(rec, audit_mode="B", allow_compensatory=True)
        if d_full["escalation_events"] > 0:
            escalation_count += 1
        if d_full["contaminated_agents"]:
            sa_triggers.append({
                "candidate_id": c["id"],
                "ground_truth": c["ground_truth"],
                "details": d_full["contamination_details"],
            })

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
            "agent_status_counts": status_counts,
            "escalation_triggered_candidates": escalation_count,
            "security_auditor_triggered_candidates": len(sa_triggers),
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
        "security_auditor_flagged_rationales": sa_triggers,
    }

    os.makedirs(os.path.dirname(args.report), exist_ok=True)
    with open(args.report, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"\n[DONE] Report written to {args.report}")
    print(f"Evaluated: {len(eval_cands)} candidates ({sum(y_true)} pos / {len(y_true)-sum(y_true)} neg), {len(eval_cfs)} CF pairs")
    print(f"SecurityAuditor triggers: {len(sa_triggers)}/{len(eval_cands)} | Escalation triggers: {escalation_count}/{len(eval_cands)}")
    print("\n--- MAIN RESULTS ---")
    for name, m in main_metrics.items():
        dfr = dfr_report[name]["overall_dfr_pct"]
        print(f"  {name:28s} | P={m['precision']:.3f} R={m['recall']:.3f} F1={m['f1']:.3f} Acc={m['accuracy']:.3f} | DFR={dfr:.1f}%")


if __name__ == "__main__":
    main()