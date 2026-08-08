"""
scoring.py
----------
Orchestrates the two-stage scoring pipeline for a single (resume, job
description) pair and produces the final weighted score used for ranking:

    Final Score = 0.70 * NLP_similarity_score (Stage 1: TF-IDF + cosine)
                + 0.30 * LLM_rubric_score      (Stage 2: LLM, out of 100)

Also builds the JSON-serializable candidate result object consumed by
app.py for the Streamlit table and CSV export.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import List, Optional

from llm import LLMClient, LLMScoreResult, score_resume_with_llm
from resume_parser import ParsedResume
from similarity import SimilarityResult, compute_tfidf_similarity
from utils import clamp

NLP_WEIGHT = 0.70
LLM_WEIGHT = 0.30


@dataclass
class CandidateResult:
    rank: int
    filename: str
    candidate_name: str
    email: str
    phone: str
    skills: List[str]
    education: List[str]
    experience_years: Optional[float]
    nlp_similarity_score: float
    llm_skills_match: float
    llm_experience_match: float
    llm_education_match: float
    llm_keyword_coverage: float
    llm_total_score: float
    final_score: float
    explanation: str
    strengths: List[str]
    gaps: List[str]
    matched_keywords: List[str]
    missing_keywords: List[str]
    used_llm_fallback: bool
    parse_error: Optional[str] = None
    llm_error: Optional[str] = None

    def to_dict(self) -> dict:
        return asdict(self)

    def to_csv_row(self) -> dict:
        """Flattened row suitable for pandas.DataFrame / CSV export."""
        return {
            "Rank": self.rank,
            "Candidate Name": self.candidate_name,
            "Filename": self.filename,
            "Email": self.email,
            "Phone": self.phone,
            "Final Score": self.final_score,
            "NLP Similarity Score": self.nlp_similarity_score,
            "LLM Total Score": self.llm_total_score,
            "Skills Match (/40)": self.llm_skills_match,
            "Experience Match (/30)": self.llm_experience_match,
            "Education Match (/15)": self.llm_education_match,
            "Keyword Coverage (/15)": self.llm_keyword_coverage,
            "Experience (Years)": self.experience_years,
            "Skills": ", ".join(self.skills),
            "Education": " | ".join(self.education),
            "Explanation": self.explanation,
            "Strengths": " | ".join(self.strengths),
            "Gaps": " | ".join(self.gaps),
            "Used Offline Fallback": self.used_llm_fallback,
        }


def score_candidate(
    parsed: ParsedResume,
    job_description: str,
    llm_client: Optional[LLMClient],
) -> CandidateResult:
    """Run Stage 1 + Stage 2 scoring for a single parsed resume."""

    if parsed.error:
        # File failed to parse (e.g. scanned PDF with no extractable text).
        return CandidateResult(
            rank=0,
            filename=parsed.filename,
            candidate_name=parsed.candidate_name,
            email="",
            phone="",
            skills=[],
            education=[],
            experience_years=None,
            nlp_similarity_score=0.0,
            llm_skills_match=0.0,
            llm_experience_match=0.0,
            llm_education_match=0.0,
            llm_keyword_coverage=0.0,
            llm_total_score=0.0,
            final_score=0.0,
            explanation=f"This resume could not be scored: {parsed.error}",
            strengths=[],
            gaps=["Resume could not be parsed."],
            matched_keywords=[],
            missing_keywords=[],
            used_llm_fallback=True,
            parse_error=parsed.error,
        )

    sim: SimilarityResult = compute_tfidf_similarity(job_description, parsed.raw_text)

    llm_result: LLMScoreResult = score_resume_with_llm(
        client=llm_client,
        job_description=job_description,
        resume_text=parsed.raw_text,
        filename=parsed.filename,
        parsed_skills=parsed.skills,
        experience_years=parsed.experience_years,
        education_lines=parsed.education,
        nlp_similarity=sim.score,
    )

    final_score = clamp(
        NLP_WEIGHT * sim.score + LLM_WEIGHT * llm_result.llm_total, 0, 100
    )

    return CandidateResult(
        rank=0,  # assigned later once all candidates are sorted
        filename=parsed.filename,
        candidate_name=parsed.candidate_name,
        email=parsed.email,
        phone=parsed.phone,
        skills=parsed.skills,
        education=parsed.education,
        experience_years=parsed.experience_years,
        nlp_similarity_score=sim.score,
        llm_skills_match=llm_result.skills_match,
        llm_experience_match=llm_result.experience_match,
        llm_education_match=llm_result.education_match,
        llm_keyword_coverage=llm_result.keyword_coverage,
        llm_total_score=llm_result.llm_total,
        final_score=round(final_score, 2),
        explanation=llm_result.explanation,
        strengths=llm_result.strengths,
        gaps=llm_result.gaps,
        matched_keywords=sim.matched_keywords,
        missing_keywords=sim.missing_keywords,
        used_llm_fallback=llm_result.used_fallback,
        llm_error=llm_result.error,
    )


def score_and_rank(
    parsed_resumes: List[ParsedResume],
    job_description: str,
    llm_client: Optional[LLMClient],
    progress_callback=None,
) -> List[CandidateResult]:
    """
    Score every parsed resume against the job description and return the
    list sorted by final_score descending, with `rank` populated.

    `progress_callback`, if provided, is called as
    progress_callback(index, total, candidate_name) after each candidate is
    scored, so a caller (e.g. Streamlit UI) can render a progress bar.
    """
    results: List[CandidateResult] = []
    total = len(parsed_resumes)
    for i, parsed in enumerate(parsed_resumes, start=1):
        result = score_candidate(parsed, job_description, llm_client)
        results.append(result)
        if progress_callback:
            progress_callback(i, total, parsed.candidate_name)

    results.sort(key=lambda r: r.final_score, reverse=True)
    for i, r in enumerate(results, start=1):
        r.rank = i
    return results
