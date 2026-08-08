<<<<<<< HEAD
# 📄 Resume Screening AI Agent

An AI agent that ingests a Job Description and a batch of resumes (PDF /
DOCX / TXT), parses and extracts candidate information (skills, education,
experience), scores every resume against the JD with a **two-stage
NLP + LLM pipeline**, ranks the candidates, and generates a detailed AI
explanation for every score. Built with Streamlit, scikit-learn, and the
Groq / OpenAI APIs.

---

## Table of Contents

- [Features](#features)
- [Two-Stage Scoring Design](#two-stage-scoring-design)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [API Setup](#api-setup)
- [How to Run](#how-to-run)
- [Using the App](#using-the-app)
- [Sample Data](#sample-data)
- [Output Format (CSV / JSON)](#output-format-csv--json)
- [Design Choices](#design-choices)
- [Limitations](#limitations)
- [Troubleshooting](#troubleshooting)

---

## Features

1. Paste or upload a Job Description (`.txt`)
2. Upload multiple resumes at once (`.pdf`, `.docx`, `.txt`) — handles 10+ easily
3. Robust text extraction (`pdfplumber` for PDF, `python-docx` for Word,
   including tables, plus plain-text handling with encoding fallback)
4. Heuristic extraction of **skills**, **education**, and **years of
   experience** from resume text
5. **Stage 1** — TF-IDF vectorization + cosine similarity (scikit-learn)
   between JD and resume text
6. **Stage 2** — LLM-based rubric scoring (Skills / Experience / Education /
   Keyword Coverage) with a structured JSON explanation
7. Weighted **Final Score = 70% NLP similarity + 30% LLM score**
8. Automatic ranking of all candidates by Final Score
9. Interactive Streamlit results table + per-candidate detail cards with
   AI explanations, strengths, gaps, and matched/missing keywords
10. One-click **CSV export** of the full ranked results (also auto-saved to
    `output/`)
11. Fully functional **offline fallback mode** (deterministic heuristic
    scoring) if no LLM API key is configured, so the app never breaks

---

## Two-Stage Scoring Design

```
                     ┌───────────────────────────┐
Job Description ───▶ │  Stage 1: TF-IDF + Cosine  │──▶ nlp_similarity_score (0-100)
Resume Text     ───▶ │  Similarity (scikit-learn) │
                     └───────────────────────────┘

                     ┌───────────────────────────────────────────┐
Job Description ───▶ │  Stage 2: LLM Rubric Scoring (Groq/OpenAI) │
Resume Text     ───▶ │  - Skills Match        (0-40)              │──▶ llm_total_score (0-100)
                     │  - Experience Match     (0-30)              │    + explanation (JSON)
                     │  - Education Match      (0-15)              │
                     │  - Keyword Coverage     (0-15)              │
                     └───────────────────────────────────────────┘

            Final Score = 0.70 × nlp_similarity_score + 0.30 × llm_total_score
                                        │
                                        ▼
                              Rank candidates (desc)
```

**Why two stages?**
- Stage 1 is fast, free, deterministic, and provides a solid statistical
  baseline based purely on term overlap/weighting — it never hallucinates
  and always runs, even without any API key.
- Stage 2 adds semantic judgment an LLM is good at (e.g. recognizing that
  "led migration to Kubernetes" demonstrates DevOps experience even if the
  word "DevOps" never appears), and produces the human-readable explanation
  hiring managers actually want to read.
- Weighting NLP similarity higher (70%) keeps the overall score grounded
  and reproducible, while still letting the LLM's judgment meaningfully
  move the ranking (30%) and — most importantly — explain *why*.

### Stage 2 JSON Schema

The LLM is prompted to return **strict JSON only**:

```json
{
  "skills_match": 34,
  "experience_match": 27,
  "education_match": 15,
  "keyword_coverage": 12,
  "llm_total": 88,
  "explanation": "3-5 sentence explanation referencing specific resume evidence...",
  "strengths": ["Strong FastAPI + PostgreSQL background", "..."],
  "gaps": ["No direct Kubernetes experience mentioned", "..."]
}
```

`llm.py` re-computes `llm_total` itself as the sum of the four sub-scores
(rather than trusting the model's arithmetic), parses the JSON defensively
(handles markdown code fences, minor formatting noise), and automatically
falls back to a deterministic rule-based scorer if the API call fails or
no key is configured — so the app is never blocked on the LLM.

---

## Project Structure

```
resume_screening_agent/
│
├── app.py                # Streamlit UI — the entrypoint (streamlit run app.py)
├── resume_parser.py       # PDF/DOCX/TXT text extraction + skills/education/experience heuristics
├── similarity.py          # Stage 1: TF-IDF + cosine similarity
├── llm.py                 # Stage 2: LLM rubric scoring + JSON explanation (Groq/OpenAI) + offline fallback
├── scoring.py              # Orchestrates Stage 1 + Stage 2 → final weighted score, ranking, CSV rows
├── utils.py                # Shared helpers: skill taxonomy, text cleaning, safe JSON parsing
├── requirements.txt
├── README.md
├── job_description.txt    # Sample Job Description
├── .env.example            # Copy to .env and add your API key
├── sample_resumes/         # 10 sample resumes (mixed PDF/DOCX/TXT)
└── output/                  # Ranked CSV exports are written here
```

---

## Installation

**Prerequisites:** Python 3.11 (3.9+ generally works too)

```bash
# 1. Clone / unzip the project, then cd into it
cd resume_screening_agent

# 2. Create and activate a virtual environment
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
```

---

## API Setup

The app supports **Groq** (recommended — fast, free tier available) or
**OpenAI** as the Stage 2 LLM provider. You only need one.

1. Copy the example env file:
   ```bash
   cp .env.example .env
   ```
2. Edit `.env` and fill in your key:
   ```ini
   LLM_PROVIDER=groq
   GROQ_API_KEY=gsk_your_key_here
   GROQ_MODEL=llama-3.3-70b-versatile
   ```
   or, for OpenAI:
   ```ini
   LLM_PROVIDER=openai
   OPENAI_API_KEY=sk-your_key_here
   OPENAI_MODEL=gpt-4o-mini
   ```
3. Get a key:
   - Groq: https://console.groq.com/keys
   - OpenAI: https://platform.openai.com/api-keys

You can also paste/override the API key and provider directly in the
Streamlit sidebar at runtime — it's not persisted to disk when entered
there.

> **No API key?** The app still works! It automatically switches to an
> **offline rule-based fallback scorer** for Stage 2 (see `llm.py`), so you
> can test the full pipeline end-to-end without any external API.

---

## How to Run

```bash
streamlit run app.py
```

Then open the URL Streamlit prints (typically `http://localhost:8501`).

---

## Using the App

1. **Job Description** — paste text directly, upload a `.txt` file, or
   click "Load sample Job Description" to use the bundled `job_description.txt`.
2. **Resumes** — upload your own PDF/DOCX/TXT files, or check "Use the 10
   bundled sample resumes" to try it instantly with `sample_resumes/`.
3. Click **🚀 Screen Candidates**.
4. Review the ranked table (sortable by Final Score, NLP Similarity, LLM
   Score, experience, etc.).
5. Expand any candidate card to see the full AI explanation, strengths,
   gaps, matched/missing JD keywords, extracted skills/education, and a
   Stage-2 sub-score bar chart.
6. Click **⬇️ Download Ranked Results as CSV** to export. A timestamped
   copy is also automatically saved under `output/`.

---

## Sample Data

`sample_resumes/` contains **10 resumes** spanning all three supported
formats, built to produce a realistic, spread-out ranking against the
bundled `job_description.txt` (a Senior Backend Python Engineer role):

| File | Format | Expected Fit |
|---|---|---|
| resume_01_ananya_rao.txt | TXT | Very strong — senior Python/FastAPI/fintech |
| resume_02_rohan_mehta.docx | DOCX | Strong — Django/Python backend, fintech |
| resume_03_priya_sharma.docx | DOCX | Moderate — full-stack, backend is secondary |
| resume_04_karan_verma.pdf | PDF | Very strong — Python + DevOps/Kubernetes |
| resume_05_neha_gupta.txt | TXT | Weak — data analyst, minimal backend/Python |
| resume_06_arjun_singh.docx | DOCX | Strong — Python fintech + ML exposure |
| resume_07_sanjay_iyer.pdf | PDF | Moderate — Java-first, transitioning to Python |
| resume_08_meera_nair.txt | TXT | Weak — QA engineer, basic scripting only |
| resume_09_vikram_desai.pdf | PDF | Very strong — principal-level Python architect |
| resume_10_ritika_kapoor.txt | TXT | Not a fit — digital marketing, no engineering |

Running the bundled sample set through the app produces a clear top-to-
bottom spread from senior Python/fintech engineers down to an unrelated
marketing profile — useful for demoing and for regression-testing changes
to the scoring logic.

---

## Output Format (CSV / JSON)

### CSV (`output/ranked_candidates_<timestamp>.csv`)

Columns: `Rank, Candidate Name, Filename, Email, Phone, Final Score,
NLP Similarity Score, LLM Total Score, Skills Match (/40),
Experience Match (/30), Education Match (/15), Keyword Coverage (/15),
Experience (Years), Skills, Education, Explanation, Strengths, Gaps,
Used Offline Fallback`.

### Internal JSON (per candidate, before CSV flattening)

Produced by `scoring.CandidateResult.to_dict()` — this is the structured
object the LLM stage's JSON output ultimately feeds into:

```json
{
  "rank": 1,
  "filename": "resume_01_ananya_rao.txt",
  "candidate_name": "Ananya Rao",
  "email": "ananya.rao@example.com",
  "phone": "+91-98765-43210",
  "skills": ["python", "fastapi", "postgresql", "..."],
  "education": ["B.Tech in Computer Science, Indian Institute of Technology (IIT), 2018"],
  "experience_years": 6.0,
  "nlp_similarity_score": 41.2,
  "llm_skills_match": 37,
  "llm_experience_match": 28,
  "llm_education_match": 15,
  "llm_keyword_coverage": 13,
  "llm_total_score": 93,
  "final_score": 56.8,
  "explanation": "...",
  "strengths": ["..."],
  "gaps": ["..."],
  "matched_keywords": ["python", "fastapi", "postgresql"],
  "missing_keywords": ["terraform", "graphql"],
  "used_llm_fallback": false
}
```

---

## Design Choices

- **Two-stage hybrid scoring** rather than pure LLM scoring: keeps costs
  and latency low (TF-IDF is instant and free), keeps the score
  reproducible/auditable, and still gets LLM-quality reasoning for the
  explanation and the harder-to-quantify sub-scores.
- **Deterministic offline fallback** (`llm.py::_fallback_score`): the app
  is a genuine standalone deliverable, not a thin API wrapper — it works
  immediately after `pip install`, with no signup required, which matters
  a lot for grading/demo scenarios.
- **Provider-agnostic `LLMClient`**: Groq and OpenAI share the OpenAI-style
  chat completion interface, so swapping providers is a one-line config
  change; both use `response_format={"type": "json_object"}` for reliable
  structured output.
- **Defensive JSON parsing** (`utils.safe_json_loads`): strips markdown
  fences and brace-matches to recover JSON even if the LLM adds stray text,
  since strict `json.loads` is too brittle for LLM output in production.
- **Recomputing `llm_total` server-side**: never trust an LLM's arithmetic;
  the four sub-scores are summed in Python to guarantee internal
  consistency with the 40/30/15/15 rubric.
- **Keyword-taxonomy skill extraction** (`utils.SKILL_KEYWORDS`) instead of
  a heavier NER model: keeps the app dependency-light and fast, is easy to
  extend for other job families, and is fully explainable (you can see
  exactly why a skill was/wasn't detected).
- **Separation of concerns**: `resume_parser.py` (parsing) has zero
  dependency on `llm.py` or Streamlit, so each module is independently
  unit-testable and reusable (e.g., in a CLI batch script).
- **Streamlit** chosen for the UI to deliver a complete, interactive,
  shareable app quickly, with native support for file uploads, tables,
  charts, and CSV download — no separate frontend needed.

---

## Limitations

- **Scanned/image-based PDFs** are not supported — `pdfplumber` extracts
  text from digital PDFs only; OCR is out of scope for this version. The
  app detects near-empty extraction and reports a clear per-resume error
  instead of silently failing.
- **Skill/education/experience extraction is heuristic**, not a trained
  NER model — very unconventional resume formats (heavy use of graphics,
  columns-as-images, non-English resumes) may reduce extraction accuracy.
- **Years-of-experience detection** relies on explicit phrases ("X years")
  or `"... | N years"` style duration annotations; resumes that only list
  raw date ranges without either pattern may yield `Unknown` experience.
- **LLM scoring is non-deterministic** by nature (even at low temperature)
  — scores may vary slightly between runs. `temperature=0.2` is used to
  minimize this while retaining natural language quality in explanations.
- **Cost/rate limits**: Stage 2 makes one LLM call per resume; very large
  batches (100+) may hit provider rate limits — consider batching/backoff
  for production scale (not implemented here).
- **No persistent database** — results exist for the current session and
  as CSV exports in `output/`; there's no candidate history or dedup
  across runs.
- **English-language resumes/JDs** are assumed; the skill taxonomy and
  TF-IDF's `stop_words="english"` are English-specific.

---

## Troubleshooting

- **"No API key set" warning in sidebar** — expected if `.env` isn't
  configured; the app still works via the offline fallback scorer. Add a
  key to get richer LLM explanations.
- **`ModuleNotFoundError`** — make sure you activated your virtualenv and
  ran `pip install -r requirements.txt`.
- **Resume shows a parse error** — the file is likely a scanned/image PDF
  with no extractable text layer; try a text-based PDF/DOCX/TXT instead.
- **LLM call fails (network/rate limit)** — the app automatically falls
  back to heuristic scoring for that resume and shows the underlying error
  in the candidate's detail card so you can diagnose it.

