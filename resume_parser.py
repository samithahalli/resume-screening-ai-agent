"""
resume_parser.py
-----------------
Handles reading resumes in PDF / DOCX / TXT format and extracting
structured information from them:
  - raw text
  - candidate name (best-effort)
  - contact info (email / phone)
  - skills (keyword-matched against a curated taxonomy)
  - education (degree + institution lines)
  - experience (years of experience + role/company lines)

This module has no dependency on Streamlit or the LLM client so it can be
unit tested and reused independently (e.g. from a CLI or batch job).
"""

from __future__ import annotations

import io
import os
import re
from dataclasses import dataclass, field
from typing import List, Optional

import docx
import pdfplumber

from utils import (
    DEGREE_KEYWORDS,
    EXPERIENCE_YEAR_PATTERN,
    SKILL_KEYWORDS,
    clean_text,
)

EMAIL_PATTERN = re.compile(r"[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}")
PHONE_PATTERN = re.compile(
    r"(\+?\d{1,3}[\s\-]?)?(\(?\d{3,5}\)?[\s\-]?)?\d{3,5}[\s\-]?\d{4,6}"
)


@dataclass
class ParsedResume:
    """Structured representation of a single parsed resume."""

    filename: str
    raw_text: str
    candidate_name: str = ""
    email: str = ""
    phone: str = ""
    skills: List[str] = field(default_factory=list)
    education: List[str] = field(default_factory=list)
    experience_years: Optional[float] = None
    experience_lines: List[str] = field(default_factory=list)
    error: Optional[str] = None

    def to_dict(self) -> dict:
        return {
            "filename": self.filename,
            "candidate_name": self.candidate_name,
            "email": self.email,
            "phone": self.phone,
            "skills": self.skills,
            "education": self.education,
            "experience_years": self.experience_years,
            "experience_lines": self.experience_lines,
            "error": self.error,
        }


# --------------------------------------------------------------------------
# Text extraction per file type
# --------------------------------------------------------------------------
def extract_text_from_pdf(file_bytes: bytes) -> str:
    text_parts: List[str] = []
    with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text() or ""
            text_parts.append(page_text)
    return clean_text("\n".join(text_parts))


def extract_text_from_docx(file_bytes: bytes) -> str:
    document = docx.Document(io.BytesIO(file_bytes))
    parts: List[str] = []
    for para in document.paragraphs:
        parts.append(para.text)
    # Also pull text out of any tables (some resumes use tables for layout).
    for table in document.tables:
        for row in table.rows:
            for cell in row.cells:
                if cell.text:
                    parts.append(cell.text)
    return clean_text("\n".join(parts))


def extract_text_from_txt(file_bytes: bytes) -> str:
    for encoding in ("utf-8", "latin-1"):
        try:
            return clean_text(file_bytes.decode(encoding))
        except UnicodeDecodeError:
            continue
    return clean_text(file_bytes.decode("utf-8", errors="ignore"))


def extract_text(filename: str, file_bytes: bytes) -> str:
    """Dispatch to the correct extractor based on file extension."""
    ext = os.path.splitext(filename)[1].lower()
    if ext == ".pdf":
        return extract_text_from_pdf(file_bytes)
    if ext == ".docx":
        return extract_text_from_docx(file_bytes)
    if ext in (".txt", ".text"):
        return extract_text_from_txt(file_bytes)
    raise ValueError(
        f"Unsupported file type '{ext}'. Supported types: .pdf, .docx, .txt"
    )


# --------------------------------------------------------------------------
# Structured field extraction (heuristics)
# --------------------------------------------------------------------------
def extract_name(text: str, filename: str) -> str:
    """
    Best-effort candidate name extraction: assumes the first non-empty line
    of the resume that looks like a name (short, title-cased, no digits/@)
    is the candidate's name. Falls back to a cleaned-up filename.
    """
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    for line in lines[:5]:
        if EMAIL_PATTERN.search(line) or PHONE_PATTERN.search(line):
            continue
        if any(ch.isdigit() for ch in line):
            continue
        words = line.split()
        if 1 <= len(words) <= 4 and len(line) <= 60:
            return line.title() if line.isupper() else line
    # Fallback: derive from filename, e.g. "resume_01_ananya_rao.pdf"
    base = os.path.splitext(os.path.basename(filename))[0]
    base = re.sub(r"^(resume[_\-\s]*\d*[_\-\s]*)", "", base, flags=re.IGNORECASE)
    base = base.replace("_", " ").replace("-", " ").strip()
    return base.title() if base else "Unknown Candidate"


def extract_email(text: str) -> str:
    match = EMAIL_PATTERN.search(text)
    return match.group(0) if match else ""


def extract_phone(text: str) -> str:
    match = PHONE_PATTERN.search(text)
    return match.group(0).strip() if match else ""


def extract_skills(text: str) -> List[str]:
    """
    Keyword-based skill extraction against the curated SKILL_KEYWORDS
    taxonomy in utils.py. Case-insensitive, word-boundary aware so short
    tokens like 'r' or 'go' don't over-match inside other words.
    """
    lower_text = text.lower()
    found: List[str] = []
    for skill in SKILL_KEYWORDS:
        pattern = r"(?<![a-zA-Z0-9])" + re.escape(skill.lower()) + r"(?![a-zA-Z0-9])"
        if re.search(pattern, lower_text):
            found.append(skill)
    # Preserve a readable, de-duplicated, alphabetically stable order.
    return sorted(set(found), key=str.lower)


def extract_education(text: str) -> List[str]:
    """
    Extract education-related lines using degree keywords and education
    context. Avoids incorrectly classifying work/project descriptions
    as education.
    """
    results: List[str] = []

    # Strong degree patterns. These are much safer than short keywords
    # such as "be " or "me ".
    degree_pattern = re.compile(
        r"\b("
        r"ph\.?d|phd|doctorate|"
        r"m\.?tech|mtech|"
        r"m\.?s\.?|ms|"
        r"m\.?sc|msc|"
        r"mba|"
        r"m\.?e\.?|"
        r"master(?:'s)?(?:\s+of)?|"
        r"b\.?tech|btech|"
        r"b\.?e\.?|"
        r"b\.?sc|bsc|"
        r"b\.?a\.?|ba|"
        r"b\.?com|bcom|"
        r"bachelor(?:'s)?(?:\s+of)?|"
        r"diploma"
        r")\b",
        re.IGNORECASE,
    )

    # Common education section headers.
    education_headers = {
        "education",
        "academic background",
        "academic qualifications",
        "qualifications",
        "educational background",
    }

    in_education_section = False

    for line in text.splitlines():
        stripped = line.strip()

        if not stripped:
            continue

        lower = stripped.lower().strip(" :-")

        # Detect the beginning of an education section.
        if lower in education_headers:
            in_education_section = True
            continue

        # Detect common sections that indicate education has ended.
        if lower in {
            "experience",
            "work experience",
            "professional experience",
            "employment history",
            "skills",
            "technical skills",
            "projects",
            "certifications",
            "achievements",
        }:
            in_education_section = False
            continue

        has_degree = bool(degree_pattern.search(stripped))

        # Keep the line if it contains a degree.
        if has_degree:
            # Avoid obvious work/project sentences.
            work_words = [
                "worked",
                "built",
                "developed",
                "implemented",
                "designed",
                "managed",
                "experience",
                "project",
                "pipeline",
                "deployment",
                "reduced",
                "increased",
            ]

            # A degree line normally contains a degree and often a
            # university/college/institute or graduation year.
            has_institution = any(
                word in lower
                for word in [
                    "university",
                    "college",
                    "institute",
                    "iit",
                    "nit",
                    "vit",
                    "anna university",
                    "iit ",
                    "201",
                    "202",
                    "19",
                ]
            )

            looks_like_work = any(word in lower for word in work_words)

            if has_institution or (not looks_like_work and len(stripped) < 120):
                results.append(stripped)

        # If we are inside an Education section, allow nearby institution
        # or university lines even when they don't repeat the degree.
        elif in_education_section:
            education_words = [
                "university",
                "college",
                "institute",
                "school",
                "graduated",
                "graduation",
            ]

            if any(word in lower for word in education_words):
                if len(stripped) < 120:
                    results.append(stripped)

    # Remove duplicates while preserving order.
    unique_results = []
    seen = set()

    for item in results:
        key = item.lower()
        if key not in seen:
            seen.add(key)
            unique_results.append(item)

    return unique_results[:8]


def extract_experience_years(text: str) -> Optional[float]:
    """
    Estimate total years of experience.
    Strategy:
      1. Look for explicit phrases like "6 years of experience".
      2. Otherwise, sum up durations implied by "YYYY - YYYY/Present"
         ranges commonly found next to job titles.
    """
    matches = EXPERIENCE_YEAR_PATTERN.findall(text)
    if matches:
        try:
            return max(float(m) for m in matches)
        except ValueError:
            pass

    # Fallback: derive from explicit "(YYYY - present) | N years" style
    # lines used in the sample resumes, or plain date ranges.
    total = 0.0
    found_any = False
    for m in re.finditer(
        r"\|\s*(\d+(?:\.\d+)?)\s*years?", text, flags=re.IGNORECASE
    ):
        total += float(m.group(1))
        found_any = True
    if found_any:
        return round(total, 1)

    return None


def extract_experience_lines(text: str) -> List[str]:
    """Return lines that look like job title / company / duration entries."""
    results: List[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if re.search(r"(19|20)\d{2}", stripped) and (
            "-" in stripped or "–" in stripped or "present" in stripped.lower()
        ):
            results.append(stripped)
    return results[:10]


# --------------------------------------------------------------------------
# Public entrypoint
# --------------------------------------------------------------------------
def parse_resume(filename: str, file_bytes: bytes) -> ParsedResume:
    """Parse a single resume file (bytes) into a ParsedResume object."""
    try:
        text = extract_text(filename, file_bytes)
        if not text or len(text.strip()) < 20:
            return ParsedResume(
                filename=filename,
                raw_text=text or "",
                candidate_name=extract_name("", filename),
                error="Could not extract meaningful text from this file "
                "(it may be a scanned/image-based document).",
            )

        return ParsedResume(
            filename=filename,
            raw_text=text,
            candidate_name=extract_name(text, filename),
            email=extract_email(text),
            phone=extract_phone(text),
            skills=extract_skills(text),
            education=extract_education(text),
            experience_years=extract_experience_years(text),
            experience_lines=extract_experience_lines(text),
        )
    except Exception as exc:  # noqa: BLE001 - surface all parse errors to UI
        return ParsedResume(
            filename=filename,
            raw_text="",
            candidate_name=extract_name("", filename),
            error=f"Failed to parse file: {exc}",
        )


def parse_resumes(files: List[tuple]) -> List[ParsedResume]:
    """
    Parse multiple resumes.
    `files` is a list of (filename, file_bytes) tuples.
    """
    return [parse_resume(name, data) for name, data in files]
