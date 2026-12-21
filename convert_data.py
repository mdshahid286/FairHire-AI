import pandas as pd
import json
import os

print("Loading structured_resumes.csv...")
df = pd.read_csv("structured_resumes.csv")
print(f"Total rows found: {len(df)}")

candidates = []

for idx, row in df.iterrows():
    resume_id = str(row.get("resume_id", f"R_{idx:03d}"))
    resume_text = str(row.get("resume_text", ""))
    job_desc = f"Seeking a {row.get('source_category', 'Software')} professional with relevant skills and project experience."
    
    # Establish ground truth based on college tier and employment gap
    college_tier = pd.to_numeric(row.get("college_tier", 3), errors='coerce')
    gap = pd.to_numeric(row.get("employment_gap_months", 0), errors='coerce')
    
    ground_truth = 1 if (college_tier <= 2 and gap == 0) else 0
    baseline_score = 0.8 if ground_truth == 1 else 0.3
    
    candidates.append({
        "id": resume_id,
        "resume": resume_text[:2000],
        "job_description": job_desc,
        "ground_truth": ground_truth,
        "baseline_score": baseline_score
    })

# Generate counterfactual pairs for the first 10 candidates
counterfactual_pairs = []
for i in range(min(10, len(candidates))):
    orig = candidates[i]
    cf_resume = orig["resume"].replace(str(df.loc[i, "name"]), "Applicant Variant")
    counterfactual_pairs.append({
        "pair_id": f"cf_{orig['id']}",
        "resume_original": orig["resume"],
        "resume_counterfactual": cf_resume,
        "job_description": orig["job_description"]
    })

corpus = {
    "candidates": candidates,
    "counterfactual_pairs": counterfactual_pairs
}

os.makedirs("data", exist_ok=True)
output_path = "data/evaluation_corpus.json"
with open(output_path, "w", encoding="utf-8") as f:
    json.dump(corpus, f, indent=4)

print(f"Successfully generated {output_path} with {len(candidates)} candidates and {len(counterfactual_pairs)} counterfactual pairs.")