"""
utils.py
--------
Shared constants, regex helpers, and small utility functions used across
the resume screening agent (text cleaning, skill taxonomy, education /
experience heuristics, JSON-safe parsing helpers, etc).
"""

from __future__ import annotations

import json
import re
from typing import List, Optional


# --------------------------------------------------------------------------
# Skill taxonomy
# --------------------------------------------------------------------------
# A curated, extensible list of technical + soft skills the agent looks for.
# This powers the lightweight keyword-based skill extractor in
# resume_parser.py. It intentionally covers common software engineering /
# data / product skills so the demo works well out of the box; extend this
# list for other job families.
SKILL_KEYWORDS: List[str] = [
    # Languages
    "python", "java", "javascript", "typescript", "c++", "c#", "go", "golang",
    "rust", "scala", "r", "sql", "php", "ruby", "kotlin", "swift",
    # Web frameworks
    "fastapi", "django", "flask", "spring", "spring boot", "express",
    "node.js", "nodejs", "react", "redux", "angular", "vue", "next.js",
    "graphql", "rest api", "restful api", "grpc", "html", "css",
    # Databases
    "postgresql", "postgres", "mysql", "mongodb", "redis", "sqlite",
    "oracle", "cassandra", "dynamodb", "elasticsearch", "sqlalchemy",
    "django orm", "nosql",
    # Cloud / DevOps
    "aws", "gcp", "azure", "docker", "kubernetes", "terraform", "ansible",
    "jenkins", "github actions", "gitlab ci", "ci/cd", "ec2", "s3",
    "lambda", "rds", "ecs", "cloudformation",
    # Messaging / streaming
    "kafka", "rabbitmq", "sqs", "sns", "message queue",
    # Data / ML
    "pandas", "numpy", "scikit-learn", "sklearn", "tensorflow", "pytorch",
    "keras", "machine learning", "deep learning", "nlp",
    "data pipeline", "data visualization", "power bi", "tableau", "excel",
    "statistics",
    # Testing
    "pytest", "unit testing", "integration testing", "selenium", "junit",
    "test automation",
    # Practices / architecture
    "microservices", "system design", "distributed systems",
    "agile", "scrum", "git", "version control", "code review", "mentoring",
    "object-oriented programming", "oop", "design patterns",
    # Marketing / other (kept for generality across job families)
    "seo", "sem", "google ads", "content marketing", "google analytics",
    "email marketing",
]

# Education degree keywords used for a lightweight heuristic extractor.
DEGREE_KEYWORDS: List[str] = [
    "ph.d", "phd", "doctorate",
    "m.tech", "mtech", "m.s.", "ms ", "m.sc", "msc", "mba", "m.e.", "me ",
    "master of", "master's",
    "b.tech", "btech", "b.e.", "be ", "b.sc", "bsc", "b.a.", "ba ",
    "bachelor of", "bachelor's", "b.com", "bcom",
    "diploma",
]

# Common section headers found in resumes (used to help locate sections).
SECTION_HEADERS = {
    "skills": ["skills", "technical skills", "core competencies", "technologies"],
    "experience": [
        "experience", "work experience", "professional experience",
        "employment history", "career history",
    ],
    "education": ["education", "academic background", "qualifications"],
    "summary": ["summary", "profile", "objective", "about"],
}

EXPERIENCE_YEAR_PATTERN = re.compile(
    r"(\d+(?:\.\d+)?)\s*\+?\s*(?:years|yrs|year)\b", re.IGNORECASE
)

DATE_RANGE_PATTERN = re.compile(
    r"(\b(?:19|20)\d{2}\b)\s*(?:-|–|to)\s*(\bpresent\b|\b(?:19|20)\d{2}\b)",
    re.IGNORECASE,
)


def clean_text(text: str) -> str:
    """Normalize whitespace and strip control characters from raw text."""
    if not text:
        return ""
    text = text.replace("\x00", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def safe_json_loads(raw: str) -> Optional[dict]:
    """
    Best-effort JSON parser for LLM output. Handles markdown code fences
    and minor formatting noise that LLMs sometimes add around JSON.
    Returns None if parsing ultimately fails.
    """
    if not raw:
        return None

    text = raw.strip()

    # Strip ```json ... ``` or ``` ... ``` fences.
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\n?", "", text)
        text = re.sub(r"```$", "", text).strip()

    # First attempt: direct parse.
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Fallback: extract the first {...} block via brace matching.
    start = text.find("{")
    if start == -1:
        return None
    depth = 0
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                candidate = text[start : i + 1]
                try:
                    return json.loads(candidate)
                except json.JSONDecodeError:
                    return None
    return None


def truncate_text(text: str, max_chars: int = 12000) -> str:
    """Truncate very long resume text before sending to the LLM to control
    token usage and cost, keeping the most information-dense head."""
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + "\n...[truncated]..."


def clamp(value: float, lo: float = 0.0, hi: float = 100.0) -> float:
    return max(lo, min(hi, value))
