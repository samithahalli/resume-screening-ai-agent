"""
app.py
------
Streamlit UI for the Resume Screening AI Agent.

Flow:
  1. User pastes/uploads a Job Description.
  2. User uploads multiple resumes (PDF / DOCX / TXT).
  3. Click "Screen Candidates" to run the two-stage pipeline:
       Stage 1: TF-IDF + Cosine Similarity (NLP baseline, 70% weight)
       Stage 2: LLM rubric scoring + explanation (30% weight)
  4. Results are ranked, shown in a table + per-candidate detail cards,
     and exportable as CSV.

Run with:  streamlit run app.py
"""

from __future__ import annotations

import os
from datetime import datetime

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from llm import LLMClient
from resume_parser import parse_resume
from scoring import score_and_rank

load_dotenv()

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

st.set_page_config(
    page_title="Resume Screening AI Agent",
    page_icon="📄",
    layout="wide",
)


# --------------------------------------------------------------------------
# Sidebar: LLM provider configuration
# --------------------------------------------------------------------------
def render_sidebar() -> LLMClient:
    st.sidebar.title("⚙️ Configuration")

    st.sidebar.markdown("### LLM Provider (Stage 2 scoring)")
    provider = st.sidebar.selectbox(
        "Provider",
        options=["groq", "openai"],
        index=0 if (os.getenv("LLM_PROVIDER", "groq") == "groq") else 1,
        help="Groq is fast and has a generous free tier. OpenAI is also supported.",
    )

    env_key_name = "GROQ_API_KEY" if provider == "groq" else "OPENAI_API_KEY"
    default_key = os.getenv(env_key_name, "")
    api_key_input = st.sidebar.text_input(
        f"{env_key_name}",
        value=default_key,
        type="password",
        help="Loaded from your .env file if present. You can override it here "
        "for this session only (not saved to disk).",
    )

    model_default = (
        os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
        if provider == "groq"
        else os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    )
    model_input = st.sidebar.text_input("Model", value=model_default)

    st.sidebar.markdown("---")
    st.sidebar.markdown(
        "### Scoring Formula\n"
        "**Stage 1 — NLP Similarity**\n"
        "TF-IDF + Cosine Similarity (0-100)\n\n"
        "**Stage 2 — LLM Rubric (0-100)**\n"
        "- Skills Match: 40\n"
        "- Experience Match: 30\n"
        "- Education Match: 15\n"
        "- Keyword Coverage: 15\n\n"
        "**Final Score**\n"
        "`0.70 × NLP Similarity + 0.30 × LLM Score`"
    )

    st.sidebar.markdown("---")
    if not api_key_input:
        st.sidebar.warning(
            "No API key set. The app will run in **offline fallback mode** "
            "using rule-based heuristic scoring for Stage 2 instead of an LLM."
        )
    else:
        st.sidebar.success(f"{provider.upper()} configured ✅")

    client = LLMClient(provider=provider, api_key=api_key_input or None, model=model_input)
    return client


# --------------------------------------------------------------------------
# Main UI
# --------------------------------------------------------------------------
def render_header():
    st.title("📄 Resume Screening AI Agent")
    st.caption(
        "Upload a Job Description and multiple resumes to automatically "
        "parse, score, rank, and explain candidate fit using a two-stage "
        "NLP + LLM pipeline."
    )


def render_jd_input() -> str:
    st.subheader("1️⃣ Job Description")
    tab_paste, tab_upload = st.tabs(["✍️ Paste text", "📁 Upload file"])

    jd_text = ""
    with tab_paste:
        default_jd = ""
        sample_path = os.path.join(os.path.dirname(__file__), "job_description.txt")
        placeholder = "Paste the full job description here..."
        jd_text = st.text_area(
            "Job Description text",
            value=default_jd,
            height=260,
            placeholder=placeholder,
            label_visibility="collapsed",
        )
        if os.path.exists(sample_path):
            if st.button("Load sample Job Description"):
                with open(sample_path, "r", encoding="utf-8") as f:
                    jd_text = f.read()
                st.session_state["jd_text_loaded"] = jd_text

    with tab_upload:
        jd_file = st.file_uploader(
            "Upload a .txt job description file", type=["txt"], key="jd_file"
        )
        if jd_file is not None:
            jd_text = jd_file.read().decode("utf-8", errors="ignore")

    # session_state override from "Load sample" button (Streamlit reruns on click)
    if st.session_state.get("jd_text_loaded"):
        jd_text = st.session_state["jd_text_loaded"]

    return jd_text.strip()


def render_resume_upload():
    st.subheader("2️⃣ Upload Resumes")
    st.caption("Supports PDF, DOCX, and TXT. Upload at least 2 resumes; the "
               "sample set includes 10 across all three formats.")
    files = st.file_uploader(
        "Upload resumes",
        type=["pdf", "docx", "txt"],
        accept_multiple_files=True,
        label_visibility="collapsed",
    )

    use_samples = st.checkbox(
        "Use the 10 bundled sample resumes instead (sample_resumes/)",
        value=False,
    )
    return files, use_samples


def load_sample_resumes():
    sample_dir = os.path.join(os.path.dirname(__file__), "sample_resumes")
    results = []
    for fname in sorted(os.listdir(sample_dir)):
        fpath = os.path.join(sample_dir, fname)
        if os.path.isfile(fpath) and fname.lower().endswith((".pdf", ".docx", ".txt")):
            with open(fpath, "rb") as f:
                results.append((fname, f.read()))
    return results


def render_score_breakdown_bar(candidate) -> None:
    breakdown_df = pd.DataFrame(
        {
            "Component": [
                "Skills Match (/40)",
                "Experience Match (/30)",
                "Education Match (/15)",
                "Keyword Coverage (/15)",
            ],
            "Score": [
                candidate.llm_skills_match,
                candidate.llm_experience_match,
                candidate.llm_education_match,
                candidate.llm_keyword_coverage,
            ],
        }
    ).set_index("Component")
    st.bar_chart(breakdown_df)


def render_results(results):
    st.subheader("3️⃣ Ranked Results")

    table_rows = []
    for r in results:
        table_rows.append(
            {
                "Rank": r.rank,
                "Candidate": r.candidate_name,
                "File": r.filename,
                "Final Score": r.final_score,
                "NLP Similarity": r.nlp_similarity_score,
                "LLM Score": r.llm_total_score,
                "Experience (yrs)": r.experience_years,
                "Top Skills": ", ".join(r.skills[:6]) if r.skills else "-",
            }
        )
    df = pd.DataFrame(table_rows)

    st.dataframe(
        df.style.background_gradient(subset=["Final Score"], cmap="Greens"),
        use_container_width=True,
        hide_index=True,
    )

    csv_df = pd.DataFrame([r.to_csv_row() for r in results])
    csv_bytes = csv_df.to_csv(index=False).encode("utf-8")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_filename = f"ranked_candidates_{timestamp}.csv"
    output_path = os.path.join(OUTPUT_DIR, output_filename)
    csv_df.to_csv(output_path, index=False)
    
    

    st.download_button(
        "⬇️ Download Ranked Results as Excel/CSV",
        data=csv_bytes,
        file_name=output_filename,
        mime="text/csv",
    )
    st.caption(f"Also saved to `output/{output_filename}`")

    st.markdown("---")
    st.subheader("4️⃣ Candidate Details & AI Explanations")

    for r in results:
        badge = "🟢" if r.final_score >= 70 else ("🟡" if r.final_score >= 45 else "🔴")
        with st.expander(
            f"{badge} #{r.rank} — {r.candidate_name}  ·  Final Score: {r.final_score}/100  ·  {r.filename}",
            expanded=(r.rank == 1),
        ):
            if r.parse_error:
                st.error(r.parse_error)
                continue

            col1, col2 = st.columns([2, 1])
            with col1:
                st.markdown("**AI Explanation**")
                st.write(r.explanation)

                if r.strengths:
                    st.markdown("**✅ Strengths**")
                    for s in r.strengths:
                        st.markdown(f"- {s}")
                if r.gaps:
                    st.markdown("**⚠️ Gaps**")
                    for g in r.gaps:
                        st.markdown(f"- {g}")

                if r.matched_keywords:
                    st.markdown("**🔑 Matched JD Keywords**")
                    st.write(", ".join(r.matched_keywords))
                if r.missing_keywords:
                    st.markdown("**🔍 Missing JD Keywords**")
                    st.write(", ".join(r.missing_keywords))

                if r.used_llm_fallback:
                    st.info(
                        "Stage 2 used offline rule-based fallback scoring "
                        "(no LLM API key configured or the API call failed)."
                        + (f" Details: {r.llm_error}" if r.llm_error else "")
                    )

            with col2:
                st.metric("Final Score", f"{r.final_score}/100")
                st.metric("NLP Similarity (Stage 1)", f"{r.nlp_similarity_score}/100")
                st.metric("LLM Rubric Score (Stage 2)", f"{r.llm_total_score}/100")
                st.metric(
                    "Experience",
                    f"{r.experience_years} yrs" if r.experience_years else "Unknown",
                )
                st.markdown("**Contact**")
                st.write(r.email or "-")
                st.write(r.phone or "-")

            st.markdown("**Score Breakdown (Stage 2 rubric)**")
            render_score_breakdown_bar(r)

            if r.skills:
                st.markdown("**Extracted Skills**")
                st.write(", ".join(r.skills))
            if r.education:
                st.markdown("**Extracted Education**")
                for e in r.education:
                    st.markdown(f"- {e}")


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main():
    render_header()
    llm_client = render_sidebar()

    jd_text = render_jd_input()
    uploaded_files, use_samples = render_resume_upload()

    st.markdown("---")
    run = st.button("🚀 Screen Candidates", type="primary", use_container_width=True)

    if run:
        if not jd_text or len(jd_text.strip()) < 30:
            st.error("Please provide a Job Description (at least a few sentences).")
            return

        files_to_process = []
        if use_samples:
            files_to_process = load_sample_resumes()
        elif uploaded_files:
            files_to_process = [(f.name, f.read()) for f in uploaded_files]

        if not files_to_process:
            st.error("Please upload at least one resume, or check 'Use the bundled sample resumes'.")
            return

        if len(files_to_process) < 2:
            st.warning("For meaningful ranking, upload 2+ resumes. Proceeding anyway.")

        with st.spinner(f"Parsing {len(files_to_process)} resume(s)..."):
            parsed_resumes = [parse_resume(name, data) for name, data in files_to_process]

        progress_bar = st.progress(0, text="Scoring candidates...")

        def on_progress(i, total, name):
            progress_bar.progress(i / total, text=f"Scored {i}/{total}: {name}")

        with st.spinner("Running Stage 1 (TF-IDF similarity) and Stage 2 (LLM rubric scoring)..."):
            results = score_and_rank(
                parsed_resumes, jd_text, llm_client, progress_callback=on_progress
            )
        progress_bar.empty()

        st.success(f"Screened and ranked {len(results)} candidate(s).")
        st.session_state["results"] = results

    if "results" in st.session_state:
        render_results(st.session_state["results"])


if __name__ == "__main__":
    main()
