"""
Streamlit UI (optional bonus deliverable).

Run with:
    streamlit run app_ui/streamlit_app.py

Lets the user upload a PDF or paste a paper URL/text, then shows:
  - which agent is currently running (via the workflow log, streamed)
  - review scores + iteration history per agent
  - the final research brief
"""

import os
import sys
import tempfile

import streamlit as st
from dotenv import load_dotenv

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
load_dotenv()

from agents.graph import build_graph  # noqa: E402
from agents.pdf_utils import load_paper_text  # noqa: E402

st.set_page_config(page_title="AI Research Paper Analyzer", page_icon="📄", layout="wide")
st.title("📄 AI-Powered Research Paper Analyzer")
st.caption("Multi-agent system: Boss Agent → Paper Analyzer → Review Agent → "
           "Summary / Citations / Insights (parallel) → Review Agent → Final Brief")

with st.sidebar:
    st.subheader("Input")
    mode = st.radio("Provide the paper as:", ["Upload PDF", "Paste text", "PDF URL"])
    paper_text = None
    uploaded_pdf_path = None

    if mode == "Upload PDF":
        f = st.file_uploader("Upload a research paper (PDF)", type=["pdf"])
        if f is not None:
            tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".pdf")
            tmp.write(f.read())
            tmp.close()
            uploaded_pdf_path = tmp.name
    elif mode == "Paste text":
        paper_text = st.text_area("Paste paper text", height=300)
    else:
        url = st.text_input("PDF URL (e.g. an arXiv PDF link)")
        if url:
            uploaded_pdf_path = None
            st.session_state["url"] = url

    provider = os.getenv("LLM_PROVIDER", "mock")
    st.info(f"LLM provider: **{provider}** (set LLM_PROVIDER in .env to change)")

    run = st.button("Run Analysis", type="primary")

if run:
    try:
        with st.spinner("Loading paper..."):
            if mode == "Upload PDF" and uploaded_pdf_path:
                text = load_paper_text(pdf_path=uploaded_pdf_path)
            elif mode == "Paste text" and paper_text:
                text = load_paper_text(text=paper_text)
            elif mode == "PDF URL" and st.session_state.get("url"):
                text = load_paper_text(url=st.session_state["url"])
            else:
                st.error("Please provide a paper first.")
                st.stop()
    except Exception as e:  # noqa: BLE001
        st.error(f"Failed to load paper: {e}")
        st.stop()

    graph = build_graph()

    progress_box = st.empty()
    log_lines = []

    with st.status("Running multi-agent workflow...", expanded=True) as status:
        final_state = None
        # LangGraph .stream() yields state deltas per super-step, so we can
        # show live "which agent is running" progress instead of one big spinner.
        for step in graph.stream({"paper_text": text, "source": mode}, stream_mode="values"):
            final_state = step
            new_log = step.get("log", [])
            for line in new_log:
                if line not in log_lines:
                    log_lines.append(line)
                    status.write(line)
        status.update(label="Workflow complete", state="complete")

    if not final_state or not final_state.get("final_brief"):
        st.error("Workflow did not produce a final brief. Check logs above.")
        st.stop()

    brief = final_state["final_brief"]
    qc = brief.get("quality_control", {})

    st.header(brief.get("paper_metadata", {}).get("title", "Research Brief"))
    meta = brief.get("paper_metadata", {})
    st.caption(f"{', '.join(meta.get('authors', []) or ['Unknown authors'])} · "
               f"{meta.get('year', 'Unknown year')} · {meta.get('venue', 'Unknown venue')}")

    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        ["Executive Summary", "Research Analysis", "Citations", "Key Insights", "Quality Control"]
    )

    with tab1:
        st.write(brief.get("executive_summary", ""))

    with tab2:
        analysis = brief.get("research_analysis", {})
        st.markdown(f"**Problem Statement:** {analysis.get('problem_statement', '')}")
        st.markdown(f"**Methodology:** {analysis.get('methodology', '')}")
        st.markdown(f"**Experiments:** {analysis.get('experiments', '')}")
        st.markdown("**Key Findings:**")
        for kf in analysis.get("key_findings", []):
            st.markdown(f"- {kf}")

    with tab3:
        for c in brief.get("citations_and_references", []):
            st.markdown(f"- **{c.get('text')}** — {c.get('context', '')}")

    with tab4:
        insights = brief.get("key_insights", {})
        st.markdown("**Takeaways**")
        for t in insights.get("takeaways", []):
            st.markdown(f"- {t}")
        st.markdown("**Practical Applications**")
        for a in insights.get("practical_applications", []):
            st.markdown(f"- {a}")
        st.markdown("**Limitations**")
        for l in insights.get("limitations", []):
            st.markdown(f"- {l}")

    with tab5:
        st.subheader("Review scores")
        st.json(qc.get("review_scores", {}))
        st.subheader("Retry counts")
        st.json(qc.get("retry_counts", {}))
        st.subheader("Review feedback")
        st.json(qc.get("review_feedback", {}))
        if brief.get("errors"):
            st.subheader("Errors")
            st.json(brief["errors"])

    st.download_button(
        "Download brief as JSON",
        data=str(brief),
        file_name="research_brief.json",
        mime="application/json",
    )
