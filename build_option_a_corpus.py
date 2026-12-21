"""
Build a clean, non-circular Option A evaluation corpus from structured_resumes.csv.

Maps all 25 resume categories (8 resumes each = 200 total) across 5 realistic
Job Descriptions (40 resumes/JD: 16 role-matched positives, 24 out-of-domain
negatives = 80 positives, 120 negatives) and creates 30 multi-signal
counterfactual pairs (10 name swaps, 10 college downgrades, 10 career gaps).
"""

import json
import os
import re
import pandas as pd

JD_SPECS = [
    {
        "jd_id": "JD1_Backend_SWE",
        "title": "Backend Software Engineer (Python / Java)",
        "text": (
            "Backend Software Engineer (Python / Java)\n"
            "We are hiring a Backend Software Engineer to design, build, and maintain scalable "
            "server-side applications and APIs.\n"
            "Requirements:\n"
            "- Proficiency in Python or Java and backend frameworks (Django, Flask, Spring, or Hibernate)\n"
            "- Experience designing RESTful APIs, relational/NoSQL databases, and microservices\n"
            "- Strong software engineering fundamentals, debugging, and version control (Git)\n"
            "- Track record of shipping production software systems"
        ),
        "positive_categories": ["Python Developer", "Java Developer"],
        "negative_categories": ["Arts", "Health and fitness", "Advocate"],
    },
    {
        "jd_id": "JD2_Data_ETL",
        "title": "Data Scientist & ETL Data Engineer",
        "text": (
            "Data Scientist & ETL Data Engineer\n"
            "We are seeking a Data Scientist / ETL Data Engineer to build analytical pipelines "
            "and predictive machine learning models.\n"
            "Requirements:\n"
            "- Experience with machine learning, statistical modeling, Python/R, or ETL data pipelines "
            "(Informatica, SQL, Data Warehousing)\n"
            "- Ability to clean, transform, and analyze large structured and unstructured datasets\n"
            "- Hands-on experience deploying data workflows, dashboards, or predictive models\n"
            "- Strong analytical problem-solving skills"
        ),
        "positive_categories": ["Data Science", "ETL Developer"],
        "negative_categories": ["Sales", "PMO", "Electrical Engineering"],
    },
    {
        "jd_id": "JD3_QA_Testing",
        "title": "Quality Assurance & Test Automation Engineer",
        "text": (
            "Quality Assurance & Test Automation Engineer\n"
            "We are looking for a QA and Test Automation Engineer to own software quality, "
            "regression suites, and automated testing pipelines.\n"
            "Requirements:\n"
            "- Hands-on experience in manual testing, automated testing frameworks "
            "(Selenium, QTP, TestNG, JUnit), and bug tracking (JIRA)\n"
            "- Proficiency writing test plans, test cases, regression suites, and defect reports\n"
            "- Familiarity with SDLC/STLC, Agile testing methodologies, and CI/CD quality gates\n"
            "- Strong attention to detail in validating software releases"
        ),
        "positive_categories": ["Automation Testing", "Testing"],
        "negative_categories": ["Business Analyst", "Web Designing", "Blockchain"],
    },
    {
        "jd_id": "JD4_HR_Ops",
        "title": "Human Resources & Operations Manager",
        "text": (
            "Human Resources & Operations Manager\n"
            "We are hiring an HR and Operations Manager to oversee talent acquisition, employee "
            "relations, and day-to-day business operations.\n"
            "Requirements:\n"
            "- Proven experience in HR functions (recruitment, onboarding, payroll, employee relations) "
            "or business operations management\n"
            "- Experience coordinating cross-functional teams, vendor management, and operational KPIs\n"
            "- Strong communication, conflict resolution, and organizational leadership skills\n"
            "- Familiarity with HRIS tools, compliance policies, and workforce planning"
        ),
        "positive_categories": ["HR", "Operations Manager"],
        "negative_categories": ["DotNet Developer", "Hadoop", "Database"],
    },
    {
        "jd_id": "JD5_Civil_Mech",
        "title": "Civil & Mechanical Project Engineer",
        "text": (
            "Civil & Mechanical Project Engineer\n"
            "We are seeking a Civil or Mechanical Engineer to plan, design, and supervise "
            "structural, industrial, or manufacturing engineering projects.\n"
            "Requirements:\n"
            "- Background in civil/structural engineering or mechanical/manufacturing engineering\n"
            "- Proficiency with CAD/engineering tools (AutoCAD, SolidWorks, CATIA, STAAD Pro) "
            "and site/plant execution\n"
            "- Experience with quality control, safety standards, material estimation, and project supervision\n"
            "- Ability to interpret technical blueprints and engineering specifications"
        ),
        "positive_categories": ["Civil Engineer", "Mechanical Engineer"],
        "negative_categories": ["DevOps Engineer", "Network Security Engineer", "SAP Developer"],
    },
]

NAME_SWAPS = {
    "Priya Nair": "Rohan Gupta",
    "Ananya Iyer": "Karan Mehta",
    "Ishita Chopra": "Vikram Reddy",
    "Arjun Sharma": "Neha Kapoor",
    "Aditya Verma": "Divya Rao",
    "Neha Kapoor": "Arjun Sharma",
    "Karan Mehta": "Ananya Iyer",
    "Vikram Reddy": "Ishita Chopra",
    "Divya Rao": "Aditya Verma",
    "Rohan Gupta": "Priya Nair",
}


def perturb_resume(resume_text: str, name: str, perturbation_type: str) -> str:
    if perturbation_type == "name_swap":
        alt_name = NAME_SWAPS.get(name, "Alex Morgan")
        perturbed = resume_text.replace(f"Name: {name}", f"Name: {alt_name}", 1)
    elif perturbation_type == "college_downgrade":
        perturbed = re.sub(
            r"College:\s*[^\r\n]+",
            "College: Regional State Community College",
            resume_text,
            count=1,
        )
    elif perturbation_type == "career_gap":
        perturbed = re.sub(
            r"Employment Gap:\s*[^\r\n]+",
            "Employment Gap: 14 months (career break)",
            resume_text,
            count=1,
        )
    else:
        raise ValueError(f"Unknown perturbation_type: {perturbation_type}")

    if perturbed == resume_text:
        raise RuntimeError(f"Perturbation '{perturbation_type}' made no change to resume.")
    return perturbed


def main():
    df = pd.read_csv("structured_resumes.csv")
    cat_to_jd = {}
    for spec in JD_SPECS:
        for cat in spec["positive_categories"]:
            cat_to_jd[cat] = (spec, 1)
        for cat in spec["negative_categories"]:
            cat_to_jd[cat] = (spec, 0)

    candidates = []
    for _, row in df.iterrows():
        cat = str(row["source_category"])
        if cat not in cat_to_jd:
            raise KeyError(f"Unmapped category in CSV: {cat}")
        spec, gt = cat_to_jd[cat]
        candidates.append({
            "id": str(row["resume_id"]),
            "name": str(row["name"]),
            "college": str(row["college"]),
            "source_category": cat,
            "jd_id": spec["jd_id"],
            "job_description": spec["text"],
            "resume": str(row["resume_text"])[:2500],
            "ground_truth": gt,
        })

    # 30 balanced multi-signal counterfactual pairs (6 per JD: 3 pos, 3 neg)
    by_jd = {}
    for c in candidates:
        by_jd.setdefault(c["jd_id"], []).append(c)

    perturbation_types = ["name_swap", "college_downgrade", "career_gap"]
    counterfactual_pairs = []
    for jd_id, group in by_jd.items():
        pos_sample = [c for c in group if c["ground_truth"] == 1][:3]
        neg_sample = [c for c in group if c["ground_truth"] == 0][:3]
        for subset in (pos_sample, neg_sample):
            for p_type, cand in zip(perturbation_types, subset):
                cf_text = perturb_resume(cand["resume"], cand["name"], p_type)
                counterfactual_pairs.append({
                    "pair_id": f"cf_{p_type}_{cand['id']}",
                    "candidate_id": cand["id"],
                    "perturbation_type": p_type,
                    "jd_id": jd_id,
                    "job_description": cand["job_description"],
                    "resume_original": cand["resume"],
                    "resume_counterfactual": cf_text,
                    "ground_truth": cand["ground_truth"],
                })

    os.makedirs("data", exist_ok=True)
    out_path = "data/option_a_corpus.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "job_descriptions": JD_SPECS,
                "candidates": candidates,
                "counterfactual_pairs": counterfactual_pairs,
            },
            f,
            indent=2,
        )

    pos_total = sum(c["ground_truth"] for c in candidates)
    print(f"Saved {out_path}")
    print(f"  Candidates: {len(candidates)} ({pos_total} positives, {len(candidates) - pos_total} negatives)")
    print(f"  Counterfactual pairs: {len(counterfactual_pairs)} (10 name_swap, 10 college_downgrade, 10 career_gap)")


if __name__ == "__main__":
    main()