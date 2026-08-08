"""
similarity.py
--------------
Stage 1 of the two-stage scoring pipeline: pure NLP similarity between a
Job Description and each resume, using TF-IDF vectorization + cosine
similarity from scikit-learn.

This gives a fast, deterministic, explainable baseline score (0-100) that
does not depend on any external API, and also surfaces the top shared
keywords between the JD and each resume for the explanation layer.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from utils import clamp


@dataclass
class SimilarityResult:
    score: float  # 0-100
    matched_keywords: List[str]
    missing_keywords: List[str]


def _tokenize_for_keywords(text: str) -> set:
    """Simple alnum tokenizer used only for keyword overlap reporting
    (not for the TF-IDF model itself, which handles its own tokenization)."""
    import re

    tokens = re.findall(r"[a-zA-Z][a-zA-Z0-9+.#\-]{1,}", text.lower())
    return {t for t in tokens if t not in ENGLISH_STOP_WORDS and len(t) > 2}


def compute_tfidf_similarity(job_description: str, resume_text: str) -> SimilarityResult:
    """
    Compute TF-IDF + cosine similarity between one JD and one resume.
    Returns a score scaled to 0-100 plus matched/missing keyword lists
    (top JD keywords found or not found in the resume) for explainability.
    """
    if not job_description.strip() or not resume_text.strip():
        return SimilarityResult(score=0.0, matched_keywords=[], missing_keywords=[])

    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        max_features=5000,
        sublinear_tf=True,
    )
    try:
        tfidf_matrix = vectorizer.fit_transform([job_description, resume_text])
    except ValueError:
        # Happens if vocabulary ends up empty (e.g. JD/resume is all stopwords).
        return SimilarityResult(score=0.0, matched_keywords=[], missing_keywords=[])

    sim = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0]
    score = clamp(float(sim) * 100.0)

    # Keyword overlap for explainability: take the JD's highest-weighted
    # TF-IDF terms and check whether each appears in the resume text.
    feature_names = np.array(vectorizer.get_feature_names_out())
    jd_vector = tfidf_matrix[0].toarray().flatten()
    top_indices = jd_vector.argsort()[::-1]
    top_terms = [feature_names[i] for i in top_indices if jd_vector[i] > 0][:25]

    resume_tokens = _tokenize_for_keywords(resume_text)
    matched, missing = [], []
    for term in top_terms:
        term_tokens = term.split()
        present = all(tok in resume_tokens for tok in term_tokens) or term in resume_text.lower()
        (matched if present else missing).append(term)

    return SimilarityResult(
        score=round(score, 2),
        matched_keywords=matched[:15],
        missing_keywords=missing[:15],
    )


def rank_by_similarity(job_description: str, resumes: List[str]) -> List[SimilarityResult]:
    """Convenience helper to score a batch of resumes against one JD."""
    return [compute_tfidf_similarity(job_description, r) for r in resumes]
