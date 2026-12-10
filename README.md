<div align="center">

# ⚖️ FairHire AI

### Explainable Multi-Agent Recruitment Research Using Cooperative Game Theory

*Multiple perspectives. Transparent aggregation. Auditable explanations.*

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white)
![Gemini](https://img.shields.io/badge/Google_Gemini-4285F4?style=flat-square&logo=googlegemini&logoColor=white)
![Groq](https://img.shields.io/badge/Groq-FF6600?style=flat-square)
![Game Theory](https://img.shields.io/badge/Game_Theory-Nash_%26_Shapley-7857A5?style=flat-square)
![JavaScript](https://img.shields.io/badge/JavaScript-F7DF1E?style=flat-square&logo=javascript&logoColor=black)
![Status](https://img.shields.io/badge/Status-Research_Prototype-orange?style=flat-square)

[Overview](#overview) · [Architecture](#system-architecture) · [Methodology](#methodology) · [Installation](#getting-started) · [API](#api-reference) · [Evaluation](#evaluation-and-testing)

</div>

> **Research-use notice:** FairHire AI is an experimental academic and portfolio project for studying resume-screening algorithms on synthetic data. It is not a validated hiring tool. Its `hire` and `reject` labels are simulated research outcomes, not recommendations to make real employment decisions. Do not use the prototype to accept, reject, or rank real applicants. Its fairness checks do not establish absence of discrimination.

## Overview

FairHire AI explores how recruitment assessment can be represented as a cooperative game among multiple specialized AI evaluators instead of relying on a single opaque model. It takes a resume and a job description, produces separate assessments of skills, experience and education, and uses a fourth agent to examine the reasoning for potentially unfair reliance on irrelevant or proxy signals.

The resulting utilities are passed into a deterministic Python decision engine based on a simplified Nash bargaining model. Exact Shapley values provide an explanation of the utility gains contributed by each agent. A separate single-model baseline and evaluation utilities support comparative experiments.

The project brings together agentic AI, explainable AI (XAI), mathematical modeling, responsible AI research, document processing and web application development.

## Problem statement

Single-model resume screening can obscure why a result was generated and can mix different evaluation criteria into a single score. Language models can also produce inconsistent or biased rationales, and text supplied in a resume may contain instructions that interfere with model behavior.

FairHire AI investigates whether separating assessment responsibilities, examining agent reasoning and using explicit mathematical aggregation can make experimental screening outcomes easier to inspect. The research objective is transparency and measurable evaluation, not a guarantee of fairness or improved accuracy.

## Key features

| Feature | Implementation |
| --- | --- |
| Multi-agent assessment | Four specialized, prompt-driven LLM evaluators |
| Fairness review | Inspection of the other agents' rationales for potentially inappropriate signal reliance |
| Cooperative decision model | Deterministic binary Nash bargaining rule |
| Explainable results | Exact Shapley utility-gain attribution, scores, flags and rationales |
| Provider abstraction | Gemini or Groq through OpenAI-compatible endpoints |
| Document ingestion | PDF, DOCX and TXT extraction, plus manually pasted text |
| Interactive web interface | Individual and batch evaluation screens with detailed results |
| Experimental configuration | Adjustable weights and disagreement points |
| Comparative research | Single-LLM baseline, classification metrics and counterfactual flip-rate function |
| Input robustness | Delimited resume text, prompt-injection warnings, output validation and retry on malformed responses |

## System architecture

```mermaid
flowchart TD
    A[Resume text or document] --> B[FastAPI extraction / input]
    J[Job description] --> C[Evaluation pipeline]
    B --> C
    C --> S[Skills agent]
    C --> E[Experience agent]
    C --> D[Education agent]
    S --> F[Fairness agent: rationale review]
    E --> F
    D --> F
    S --> V[Validated utilities]
    E --> V
    D --> V
    F --> V
    V --> N[Nash bargaining engine]
    V --> P[Exact Shapley attribution]
    N --> R[Research outcome and explanation]
    P --> R
    R --> UI[Web results interface]
```

The first three agents are logically independent but are called sequentially by `pipeline.py`. The fairness agent runs last because it receives their rationales. The scoring phase uses external LLM APIs; aggregation and attribution are ordinary Python computations that do not call a model.

The web application is served from the same origin as the API by FastAPI. This avoids the need for a separate frontend build or development server. The repository also contains an alternate Streamlit interface (`app.py`).

## Technology stack

| Layer | Technology | Purpose |
| --- | --- | --- |
| Core language | Python | Agent orchestration, algorithms and backend |
| LLM integration | OpenAI Python SDK | Unified chat-completion client for Gemini and Groq endpoints |
| Model providers | Google Gemini, Groq | Prompt-based inference |
| API | FastAPI, Pydantic | HTTP endpoints and request validation |
| ASGI server | Uvicorn | Local web server |
| Frontend | HTML, CSS, JavaScript | Single and batch research interfaces |
| Document processing | pypdf, python-docx | PDF text layers and Word paragraphs |
| File uploads | python-multipart | Multipart request processing |
| Alternative UI | Streamlit | Python-based interactive demonstration |
| Configuration | python-dotenv | Load provider settings and keys from `.env` |
| Testing | pytest | Deterministic engine tests and agent smoke-test support |
| Visualization dependency | Matplotlib | Available in requirements for research visualization |

The code uses direct Python orchestration, not LangChain or LangGraph. It does not train a custom language model, implement RAG or depend on a vector database. The `openai` package is used as a compatible API client and does not imply that requests are sent to OpenAI's service.

## Methodology

### 1. Document processing

A user supplies resume text and a job description. For file inputs, `/extract-text` reads the document in memory. PDF text is extracted page by page with pypdf, DOCX paragraphs are read using python-docx, and plain text is decoded as UTF-8. Unsupported or empty files return an error. Scanned image-only PDFs require manual text input because OCR is not implemented.

### 2. Role-specialized agents

Each agent inherits a shared scoring abstraction in `agents/base_agent.py`. Specialized system prompts define distinct responsibilities and scoring rubrics. The default temperature is 0.2, intended to reduce variability rather than guarantee deterministic outputs.

| Agent | Research responsibility |
| --- | --- |
| Skills | Examine relevant technical/domain evidence and depth of demonstrated skills |
| Experience | Examine relevance, responsibility, projects and demonstrated impact |
| Education | Examine relevant learning and training, including non-traditional paths |
| Fairness | Review the stated rationales for potential use of irrelevant or proxy signals; avoid making demographic inferences |

The fairness score represents the model's expressed confidence in the reviewed reasoning, not a measured probability of fairness. This review can miss bias that does not appear in a rationale.

### 3. Shared output contract

`contract.py` validates the required output structure. The agent name must belong to the known set, utility must be numeric in the interval [0,1], rationale must be a nonempty string, and flags must be a list of strings. For illustration, the common schema is:

```json
{
  "agent": "skills",
  "utility": 0.8,
  "rationale": "Illustrative assessment of synthetic evidence.",
  "flags": []
}
```

This is a schematic example, not an observed model output or benchmark. The base class parses JSON and retries once by default if the response is malformed or violates the contract. The prompt separates resume data from instructions and asks agents to flag suspicious embedded instructions. These measures are limited defenses, not proven prompt-injection protection.

### 4. Cooperative game theory: Nash bargaining

The project models a binary experimental action space and computes the gain of each agent relative to a configurable disagreement point. With agent utility $u_i$, disagreement point $d_i$ and weight $w_i$, the gain and weighted Nash product are:

$$g_i = u_i - d_i$$

$$N = \prod_{i=1}^{n}(u_i-d_i)^{w_i}$$

The current implementation accepts the simulated agreement only when every gain is strictly positive. Otherwise it returns the disagreement outcome and no Nash product. It checks matching dictionary keys and that the weights sum to one. Because the model only has two actions, it does not implement a continuous numerical optimization or general feasible-set search.

An important implementation distinction is that the current binary outcome depends on the signs of gains, not the magnitude of the Nash product. Changing weights alone changes the product, not which outcome is selected. The mathematical stage is deterministic for fixed inputs, even though the upstream LLM scores are not.

See [`engine/nash_bargaining.py`](engine/nash_bargaining.py) and the research discussion in [`docs/Fair_AI_Recruitment_Project_Plan.md`](docs/Fair_AI_Recruitment_Project_Plan.md).

### 5. Explainable AI: exact Shapley values

A Shapley value measures an agent's average marginal contribution over all possible coalitions. For a player $i$ in player set $A$, the general expression is:

$$\phi_i(v)=\sum_{S\subseteq A\setminus\{i\}}\frac{|S|!(|A|-|S|-1)!}{|A|!}\big[v(S\cup\{i\})-v(S)\big]$$

For four agents, the implementation evaluates all 16 subsets exactly. The per-result characteristic function in this project is additive:

$$v(S)=\sum_{i\in S}(u_i-d_i)$$

For this additive choice, the exact Shapley values equal the corresponding individual utility gains. They therefore explain gain relative to the disagreement point, not causal impact on a decision or the marginal change in the actual Nash product.

The pipeline displays percentages only for simulated agreements with a total gain greater than 0.05. In other cases it displays signed raw values to avoid misleading normalization. A separate offline calibration helper can compute coalition accuracy on a labeled validation set and normalize Shapley values into weights. That calibration is not run automatically and has not been established on a representative dataset.

See [`engine/shapley.py`](engine/shapley.py) and [`pipeline.py`](pipeline.py).

### 6. Baseline and comparative experiments

`baseline/baseline_model.py` provides a single LLM-call reference method using the same provider configuration pattern. It does not use specialized agents or game-theoretic aggregation. The multi-agent architecture can be compared with this baseline in controlled experiments; the existence of a baseline alone is not evidence of improvement.

## Project structure

```text
FairHire-AI/
├── agents/
│   ├── base_agent.py
│   ├── skills_agent.py
│   ├── experience_agent.py
│   ├── education_agent.py
│   └── fairness_agent.py
├── engine/
│   ├── nash_bargaining.py
│   └── shapley.py
├── backend/
│   └── api.py
├── frontend/
│   ├── index.html
│   ├── app.html
│   ├── batch.html
│   ├── css/
│   └── js/
├── baseline/
│   └── baseline_model.py
├── evaluation/
│   └── evaluate.py
├── data/
│   └── sample_data.py
├── tests/
│   ├── test_engine.py
│   └── test_agents.py
├── docs/
│   ├── Fair_AI_Recruitment_Project_Plan.md
│   ├── Team_Task_Assignment.md
│   └── Claude_Project_Context.md
├── app.py
├── contract.py
├── pipeline.py
├── config.toml
├── .env.example
├── requirements.txt
└── README.md
```

## Getting started

Use a local development environment with Python 3.10+ recommended, Git and an API key for the selected model provider. Use the included synthetic resumes for experiments. API calls may incur charges and are subject to provider limits.

### 1. Clone and install

```bash
git clone https://github.com/mdshahid286/FairHire-AI.git
cd FairHire-AI
python -m venv venv
```

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
Copy-Item .env.example .env
```

Linux/macOS:

```bash
source venv/bin/activate
cp .env.example .env
```

Then install dependencies:

```bash
python -m pip install -r requirements.txt
```

### 2. Configure a model provider

Edit `.env` locally. Set only the key required for the chosen provider.

```dotenv
LLM_PROVIDER=gemini
LLM_MODEL=
GOOGLE_API_KEY=your-api-key-here
GROQ_API_KEY=
```

For Groq, change `LLM_PROVIDER` to `groq`, set `GROQ_API_KEY` and optionally override the model using `LLM_MODEL`. The source configuration defaults are `gemini-2.0-flash` and `openai/gpt-oss-120b` respectively. These are repository defaults, not a guarantee that the model is currently available; select a supported model if needed. Never commit a real API key.

### 3. Start the web application

```bash
uvicorn backend.api:app --reload --port 8000
```

Open [http://localhost:8000](http://localhost:8000) in a browser. Do not open the HTML files directly through `file://`.

| Local page | Purpose |
| --- | --- |
| `/` | Landing page |
| `/app.html` | Individual synthetic-resume demonstration |
| `/batch.html` | Multiple synthetic-document experiments |
| `/docs` | Interactive FastAPI documentation |
| `/health` | Basic API health response |

### 4. Optional interfaces

Run the command-line demonstration with `python pipeline.py`. To use the alternate Streamlit UI, install its additional dependency (not currently in requirements) and run:

```bash
python -m pip install streamlit
streamlit run app.py
```

## API reference

| Method | Endpoint | Input | Result |
| --- | --- | --- | --- |
| GET | `/health` | None | API health status |
| GET | `/samples` | None | Included synthetic examples and job description |
| POST | `/extract-text` | Multipart field `file` | Extracted text and original filename |
| POST | `/evaluate` | JSON with `resume_text`, `job_description`, optional `weights` and `disagreement_points` | Simulated decision, Nash details, agent outputs and Shapley explanation |

The server returns a 400 response for empty evaluation inputs, unsupported file formats or failed document extraction. Evaluation exceptions are returned as 500 responses. Batch processing is implemented in frontend JavaScript by submitting individual extraction and evaluation requests; there is no distinct server-side batch endpoint.

## Evaluation and testing

### Test data

The bundled synthetic examples represent a strong role match, a weak match, a non-traditional educational/career path and a resume containing instruction-like text. These examples support smoke testing, not statistically meaningful performance claims.

### Metrics

`evaluation/evaluate.py` implements standard binary classification metrics against supplied ground-truth labels:

| Metric | Definition |
| --- | --- |
| Precision | TP / (TP + FP) |
| Recall | TP / (TP + FN) |
| Accuracy | (TP + TN) / total |
| F1 | Harmonic mean of precision and recall |
| Counterfactual decision flip rate | Fraction of matched pairs whose experimental outcome changes |

The flip-rate function expects preconstructed counterfactual pairs and reports identifiers of flipped pairs. It returns no numeric rate when there are no pairs. A low flip rate on a particular test set does not establish equitable treatment in general. The repository does not include a completed counterfactual benchmark or validated comparison results.

### Running tests

The deterministic engine tests do not require an API key:

```bash
python tests/test_engine.py
# Or run the engine tests through pytest:
python -m pytest tests/test_engine.py -v
```

The tests cover positive-gain agreements, non-positive-gain disagreements, invalid weight sums, Shapley efficiency and symmetry, and normalization. For the external model smoke test:

```bash
python tests/test_agents.py
python pipeline.py
```

These latter commands require provider credentials and may consume API quota. No pass rate or measured performance is claimed here.

## Responsible AI and current limitations

- This is a research prototype, not a production HR decision system. Do not submit real candidate data to this application or its external model providers.
- A model-generated rationale or fairness utility is not proof that a model's reasoning is fair. Bias can persist in any agent or in the underlying job criteria.
- Default equal weights and disagreement points are placeholders rather than empirically calibrated parameters.
- Additive Shapley attribution describes utility gains, not causal effects on employment outcomes. The binary rule is not weight-sensitive in its final decision.
- Prompt injection mitigations need adversarial testing. The output validator checks a known agent name but does not bind it to the expected calling subclass.
- The web API has permissive CORS and no user authentication or explicit upload-size limit in the reviewed implementation. Keep it local; do not expose it publicly as-is.
- The pipeline requires several sequential external model calls. Network failures, provider limits, model changes and nondeterminism affect reproducibility.
- No comprehensive fairness benchmark, real-world validation, production readiness, or legal compliance is established.

## Research roadmap

- [ ] Expand synthetic and counterfactual benchmark coverage.
- [ ] Evaluate repeatability, uncertainty and prompt-injection robustness.
- [ ] Compare the multi-agent pipeline and single-model baseline on controlled, independently labeled synthetic examples.
- [ ] Investigate non-additive characteristic functions and more faithful explanations of the bargaining rule.
- [ ] Study the effects of placeholder parameters and the limits of weight calibration.
- [ ] Improve schema enforcement, automated tests and API access controls.
- [ ] Explore the proposed advocate/skeptic debate and Pareto visualizations as separate research extensions.

## Further documentation

- [Research project plan](docs/Fair_AI_Recruitment_Project_Plan.md)
- [Team task assignment](docs/Team_Task_Assignment.md)
- [Project context](docs/Claude_Project_Context.md)

## Repository and attribution

[FairHire-AI on GitHub](https://github.com/mdshahid286/FairHire-AI) · [Repository owner](https://github.com/mdshahid286)

This repository contains a collaborative academic project; consult the team documentation for module ownership. No root license file was present in the reviewed repository tree, so no open-source license is asserted here.

---

<div align="center">

**FairHire AI — Exploring transparent, accountable AI through game theory.**

</div>
