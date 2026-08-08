"""
llm.py
------
Stage 2 of the two-stage scoring pipeline: an LLM (Groq or OpenAI) rubric
score plus a natural-language explanation for each resume against the Job
Description.

The LLM is prompted to return STRICT JSON with the following schema:

{
  "skills_match": 0-40,
  "experience_match": 0-30,
  "education_match": 0-15,
  "keyword_coverage": 0-15,
  "llm_total": 0-100,          # sum of the four sub-scores
  "explanation": "string",     # detailed, human-readable justification
  "strengths": ["..."],
  "gaps": ["..."]
}

Final Score (computed in scoring.py, not here) =
    0.70 * NLP_similarity_score + 0.30 * llm_total

If no API key is configured, or the API call fails, this module falls back
to a deterministic, rule-based heuristic score + templated explanation so
the app remains fully functional in offline/demo mode.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import List, Optional

from utils import clamp, safe_json_loads, truncate_text

# --------------------------------------------------------------------------
# Provider configuration
# --------------------------------------------------------------------------
# Supported providers: "groq" (default, fast + cheap) or "openai".
# Configure via environment variables (see README / .env.example):
#   LLM_PROVIDER=groq|openai
#   GROQ_API_KEY=...
#   OPENAI_API_KEY=...
#   GROQ_MODEL=llama-3.3-70b-versatile      (optional override)
#   OPENAI_MODEL=gpt-4o-mini                (optional override)

DEFAULT_GROQ_MODEL = "llama-3.3-70b-versatile"
DEFAULT_OPENAI_MODEL = "gpt-4o-mini"

SCORING_SYSTEM_PROMPT = """You are an expert technical recruiter and resume \
screening assistant. You evaluate how well a candidate's resume matches a \
given Job Description (JD) using a strict numeric rubric, and you explain \
your reasoning clearly and fairly. You are objective, consistent, and base \
your judgment ONLY on the text provided (do not assume unstated skills). \
You always respond with valid JSON and nothing else - no markdown, no \
commentary outside the JSON object."""

SCORING_USER_TEMPLATE = """Evaluate the following RESUME against the JOB \
DESCRIPTION and score it using this exact rubric:

- skills_match: 0-40 points. How well do the candidate's listed/demonstrated \
skills align with the required and preferred skills in the JD?
- experience_match: 0-30 points. Does the candidate's years of experience, \
seniority, and past role responsibilities align with what the JD requires?
- education_match: 0-15 points. Does the candidate's education meet or \
exceed the JD's stated requirements?
- keyword_coverage: 0-15 points. How many important JD keywords/technologies \
(tools, frameworks, domain terms) appear in the resume?

Respond with ONLY a JSON object in exactly this schema (no extra text):
{{
  "skills_match": <integer 0-40>,
  "experience_match": <integer 0-30>,
  "education_match": <integer 0-15>,
  "keyword_coverage": <integer 0-15>,
  "llm_total": <integer 0-100, must equal the sum of the four scores above>,
  "explanation": "<3-5 sentence explanation of the overall fit, written for \
a hiring manager, referencing specific evidence from the resume>",
  "strengths": ["<short strength 1>", "<short strength 2>", "..."],
  "gaps": ["<short gap 1>", "<short gap 2>", "..."]
}}

JOB DESCRIPTION:
\"\"\"
{job_description}
\"\"\"

RESUME ({filename}):
\"\"\"
{resume_text}
\"\"\"
"""


@dataclass
class LLMScoreResult:
    skills_match: float = 0.0
    experience_match: float = 0.0
    education_match: float = 0.0
    keyword_coverage: float = 0.0
    llm_total: float = 0.0
    explanation: str = ""
    strengths: List[str] = field(default_factory=list)
    gaps: List[str] = field(default_factory=list)
    used_fallback: bool = False
    error: Optional[str] = None

    def to_dict(self) -> dict:
        return {
            "skills_match": self.skills_match,
            "experience_match": self.experience_match,
            "education_match": self.education_match,
            "keyword_coverage": self.keyword_coverage,
            "llm_total": self.llm_total,
            "explanation": self.explanation,
            "strengths": self.strengths,
            "gaps": self.gaps,
            "used_fallback": self.used_fallback,
            "error": self.error,
        }


# --------------------------------------------------------------------------
# Provider-agnostic client
# --------------------------------------------------------------------------
class LLMClient:
    """Thin wrapper around Groq / OpenAI chat completion APIs so the rest
    of the app doesn't need to know which provider is configured."""

    def __init__(
        self,
        provider: Optional[str] = None,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
    ):
        self.provider = (provider or os.getenv("LLM_PROVIDER") or "groq").lower()
        self._client = None
        self.model = model
        self.configured = False
        self.init_error: Optional[str] = None

        try:
            if self.provider == "groq":
                key = api_key or os.getenv("GROQ_API_KEY")
                if not key:
                    self.init_error = "GROQ_API_KEY is not set."
                    return
                from groq import Groq  # imported lazily to keep startup fast

                self._client = Groq(api_key=key)
                self.model = self.model or os.getenv("GROQ_MODEL", DEFAULT_GROQ_MODEL)
                self.configured = True

            elif self.provider == "openai":
                key = api_key or os.getenv("OPENAI_API_KEY")
                if not key:
                    self.init_error = "OPENAI_API_KEY is not set."
                    return
                from openai import OpenAI

                self._client = OpenAI(api_key=key)
                self.model = self.model or os.getenv("OPENAI_MODEL", DEFAULT_OPENAI_MODEL)
                self.configured = True
            else:
                self.init_error = f"Unknown LLM_PROVIDER '{self.provider}'."
        except Exception as exc:  # noqa: BLE001
            self.init_error = f"Failed to initialize {self.provider} client: {exc}"

    def chat_json(self, system_prompt: str, user_prompt: str, max_tokens: int = 800) -> str:
        """Send a chat completion request and return the raw text response.
        Raises on failure so callers can decide how to fall back."""
        if not self.configured or self._client is None:
            raise RuntimeError(self.init_error or "LLM client is not configured.")

        if self.provider == "groq":
            response = self._client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.2,
                max_tokens=max_tokens,
                response_format={"type": "json_object"},
            )
            return response.choices[0].message.content

        if self.provider == "openai":
            response = self._client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.2,
                max_tokens=max_tokens,
                response_format={"type": "json_object"},
            )
            return response.choices[0].message.content

        raise RuntimeError(f"Unsupported provider '{self.provider}'.")


# --------------------------------------------------------------------------
# Rule-based fallback (used when no API key / API call fails)
# --------------------------------------------------------------------------
def _fallback_score(
    job_description: str,
    resume_text: str,
    parsed_skills: List[str],
    experience_years: Optional[float],
    education_lines: List[str],
    nlp_similarity: float,
) -> LLMScoreResult:
    """
    Deterministic heuristic scorer used when the LLM is unavailable, so the
    app remains fully usable offline / without an API key. Derives each
    rubric sub-score from simple, explainable signals.
    """
    jd_lower = job_description.lower()

    # Skills match: fraction of extracted resume skills that also appear
    # in the JD text, scaled to 40, blended with overall NLP similarity.
    jd_skill_hits = [s for s in parsed_skills if s.lower() in jd_lower]
    skill_ratio = (len(jd_skill_hits) / max(len(parsed_skills), 1)) if parsed_skills else 0.0
    skills_match = clamp(0.6 * skill_ratio * 40 + 0.4 * (nlp_similarity / 100) * 40, 0, 40)

    # Experience match: look for a required years figure in the JD and
    # compare it to the candidate's estimated experience.
    import re

    required_years = None
    m = re.search(r"(\d+)\s*-\s*(\d+)\s*years", jd_lower)
    if m:
        required_years = (float(m.group(1)) + float(m.group(2))) / 2
    else:
        m2 = re.search(r"(\d+)\s*\+?\s*years", jd_lower)
        if m2:
            required_years = float(m2.group(1))

    if experience_years is None:
        experience_match = 15.0  # unknown -> neutral middle score
    elif required_years is None:
        experience_match = clamp(min(experience_years, 8) / 8 * 30, 0, 30)
    else:
        ratio = experience_years / required_years if required_years > 0 else 1.0
        ratio = min(ratio, 1.3)
        experience_match = clamp(ratio * 30, 0, 30)

    # Education match: any recognized degree keyword present = decent score.
    education_match = 12.0 if education_lines else 6.0
    if any(k in " ".join(education_lines).lower() for k in ["m.tech", "m.s.", "master", "phd", "ph.d"]):
        education_match = 15.0

    # Keyword coverage: reuse NLP similarity as a proxy, scaled to 15.
    keyword_coverage = clamp((nlp_similarity / 100) * 15, 0, 15)

    total = clamp(skills_match + experience_match + education_match + keyword_coverage)

    strengths = []
    if jd_skill_hits:
        strengths.append(
            "Overlapping skills with JD: " + ", ".join(jd_skill_hits[:6])
        )
    if experience_years:
        strengths.append(f"Approximately {experience_years} years of relevant experience.")

    gaps = []
    missing = [s for s in parsed_skills if s.lower() not in jd_lower]
    if required_years and (experience_years or 0) < required_years:
        gaps.append(
            f"Experience ({experience_years or 0} yrs) is below the JD's target of ~{required_years:.0f} yrs."
        )
    if not education_lines:
        gaps.append("No clearly recognized degree/education section detected.")

    explanation = (
        f"[Offline heuristic scoring - no LLM API key configured] Based on keyword "
        f"and rule-based analysis, this candidate scores {total:.1f}/100. "
        f"Skills overlap contributed {skills_match:.1f}/40, experience alignment "
        f"contributed {experience_match:.1f}/30, education contributed "
        f"{education_match:.1f}/15, and general keyword coverage contributed "
        f"{keyword_coverage:.1f}/15. "
        + (f"Matched skills include {', '.join(jd_skill_hits[:8])}. " if jd_skill_hits else "")
        + "Configure GROQ_API_KEY or OPENAI_API_KEY for a richer, LLM-generated "
        "explanation with nuanced reasoning."
    )

    return LLMScoreResult(
        skills_match=round(skills_match, 1),
        experience_match=round(experience_match, 1),
        education_match=round(education_match, 1),
        keyword_coverage=round(keyword_coverage, 1),
        llm_total=round(total, 1),
        explanation=explanation,
        strengths=strengths or ["No strong standout signals detected."],
        gaps=gaps or ["No major gaps detected from available heuristics."],
        used_fallback=True,
    )


# --------------------------------------------------------------------------
# Public entrypoint
# --------------------------------------------------------------------------
def score_resume_with_llm(
    client: Optional[LLMClient],
    job_description: str,
    resume_text: str,
    filename: str,
    parsed_skills: Optional[List[str]] = None,
    experience_years: Optional[float] = None,
    education_lines: Optional[List[str]] = None,
    nlp_similarity: float = 0.0,
) -> LLMScoreResult:
    """
    Run Stage 2 LLM scoring for a single resume. Falls back to a
    deterministic heuristic scorer if no client is configured or the API
    call fails for any reason (network error, invalid JSON, rate limit...).
    """
    parsed_skills = parsed_skills or []
    education_lines = education_lines or []

    if client is None or not client.configured:
        result = _fallback_score(
            job_description, resume_text, parsed_skills, experience_years,
            education_lines, nlp_similarity,
        )
        if client is not None and client.init_error:
            result.error = client.init_error
        return result

    user_prompt = SCORING_USER_TEMPLATE.format(
        job_description=truncate_text(job_description, 6000),
        filename=filename,
        resume_text=truncate_text(resume_text, 10000),
    )

    try:
        raw = client.chat_json(SCORING_SYSTEM_PROMPT, user_prompt)
        data = safe_json_loads(raw)
        if not data:
            raise ValueError("LLM did not return parseable JSON.")

        skills_match = clamp(float(data.get("skills_match", 0)), 0, 40)
        experience_match = clamp(float(data.get("experience_match", 0)), 0, 30)
        education_match = clamp(float(data.get("education_match", 0)), 0, 15)
        keyword_coverage = clamp(float(data.get("keyword_coverage", 0)), 0, 15)
        # Recompute total ourselves rather than trusting the model's math.
        llm_total = round(
            skills_match + experience_match + education_match + keyword_coverage, 1
        )

        return LLMScoreResult(
            skills_match=round(skills_match, 1),
            experience_match=round(experience_match, 1),
            education_match=round(education_match, 1),
            keyword_coverage=round(keyword_coverage, 1),
            llm_total=llm_total,
            explanation=str(data.get("explanation", "")).strip(),
            strengths=list(data.get("strengths", []) or []),
            gaps=list(data.get("gaps", []) or []),
            used_fallback=False,
        )
    except Exception as exc:  # noqa: BLE001 - network/parsing/API errors
        result = _fallback_score(
            job_description, resume_text, parsed_skills, experience_years,
            education_lines, nlp_similarity,
        )
        result.error = f"LLM call failed, used offline fallback scoring: {exc}"
        return result
