"""
agents.py
---------
Each function is a LangGraph node: (state) -> partial state update.

Design:
  - boss_start        : entry point, initializes bookkeeping fields
  - paper_analyzer     : Sub-agent 1
  - summary_generator   : Sub-agent 2
  - citation_extractor  : Sub-agent 3
  - key_insights        : Sub-agent 4 (bonus)
  - review_node_factory : builds a Review Agent bound to a specific target field
  - boss_combine       : Boss Agent assembles the final research brief
"""

import logging
from typing import Any, Dict

from .llm_client import call_llm, LLMError
from .schemas import (
    AnalysisResult,
    SummaryResult,
    CitationsResult,
    KeyInsightsResult,
    ReviewResult,
)
from .state import ResearchState

logger = logging.getLogger("agents.agents")

QUALITY_THRESHOLD = 7
MAX_RETRIES = 2


def _log(state: ResearchState, msg: str) -> list:
    """Returns a single-item delta list. `log` uses an operator.add reducer in
    the state schema, so LangGraph concatenates this onto the running log
    instead of us needing to read+copy+append the whole history here (which
    would double-count when parallel branches write in the same superstep)."""
    logger.info(msg)
    return [msg]


# --------------------------------------------------------------------------
# Boss Agent: entry point
# --------------------------------------------------------------------------
def boss_start(state: ResearchState) -> Dict[str, Any]:
    return {
        "review_scores": {},
        "review_feedback": {},
        "retry_counts": {"analysis": 0, "summary": 0, "citations": 0, "insights": 0},
        "errors": [],
        "log": _log(state, "Boss Agent: received paper, delegating to Paper Analyzer."),
    }


# --------------------------------------------------------------------------
# Sub-agent 1: Paper Analyzer
# --------------------------------------------------------------------------
def paper_analyzer(state: ResearchState) -> Dict[str, Any]:
    system = (
        "You are a meticulous research paper analyst. Read the provided paper text and "
        "extract its problem statement, methodology, experiments, key findings, and metadata. "
        "Be faithful to the source text -- do not invent results. "
        "Respond with ONLY a JSON object matching this schema: "
        "{problem_statement: str, methodology: str, experiments: str, "
        "key_findings: [str], metadata: {title, authors: [str], year, venue}}"
    )
    user = f"PAPER TEXT:\n\n{state['paper_text']}"
    try:
        result: AnalysisResult = call_llm(system, user, AnalysisResult)
        return {
            "analysis": result.model_dump(),
            "log": _log(state, "Paper Analyzer: extracted methodology, findings, metadata."),
        }
    except LLMError as e:
        return {
            "analysis": None,
            "errors": [f"paper_analyzer: {e}"],
            "log": _log(state, f"Paper Analyzer: FAILED ({e})."),
        }


# --------------------------------------------------------------------------
# Sub-agent 2: Summary Generator
# --------------------------------------------------------------------------
def summary_generator(state: ResearchState) -> Dict[str, Any]:
    system = (
        "You are an expert scientific writer. Write a clear, concise executive summary of the "
        "research paper below, 150-200 words, covering: the problem, the approach, and the "
        "results. Plain language, no jargon dumping. "
        "Respond with ONLY JSON: {executive_summary: str, word_count: int}"
    )
    analysis = state.get("analysis") or {}
    user = (
        f"PAPER TEXT (may be truncated):\n\n{state['paper_text'][:8000]}\n\n"
        f"PRIOR ANALYSIS (for grounding):\n{analysis}"
    )
    try:
        result: SummaryResult = call_llm(system, user, SummaryResult)
        return {
            "summary": result.model_dump(),
            "log": _log(state, "Summary Generator: produced executive summary."),
        }
    except LLMError as e:
        return {"summary": None, "errors": [f"summary_generator: {e}"], "log": _log(state, f"Summary Generator: FAILED ({e}).")}


# --------------------------------------------------------------------------
# Sub-agent 3: Citation Extractor
# --------------------------------------------------------------------------
def citation_extractor(state: ResearchState) -> Dict[str, Any]:
    system = (
        "You extract citations and references from academic paper text. Identify papers "
        "cited/referenced and, where possible, the context in which each is used. "
        "Respond with ONLY JSON: {citations: [{text: str, context: str|null}], total_found: int}"
    )
    user = f"PAPER TEXT:\n\n{state['paper_text']}"
    try:
        result: CitationsResult = call_llm(system, user, CitationsResult)
        return {
            "citations": result.model_dump(),
            "log": _log(state, f"Citation Extractor: found {result.total_found} citations."),
        }
    except LLMError as e:
        return {"citations": None, "errors": [f"citation_extractor: {e}"], "log": _log(state, f"Citation Extractor: FAILED ({e}).")}


# --------------------------------------------------------------------------
# Sub-agent 4: Key Insights (bonus)
# --------------------------------------------------------------------------
def key_insights(state: ResearchState) -> Dict[str, Any]:
    system = (
        "You translate research findings into practical takeaways. Given the paper analysis "
        "below, list concrete takeaways, practical applications, and any notable limitations. "
        "Respond with ONLY JSON: {takeaways: [str], practical_applications: [str], limitations: [str]}"
    )
    analysis = state.get("analysis") or {}
    user = f"PAPER ANALYSIS:\n{analysis}\n\nRAW PAPER EXCERPT:\n{state['paper_text'][:6000]}"
    try:
        result: KeyInsightsResult = call_llm(system, user, KeyInsightsResult)
        return {
            "insights": result.model_dump(),
            "log": _log(state, "Key Insights Agent: generated takeaways & applications."),
        }
    except LLMError as e:
        return {"insights": None, "errors": [f"key_insights: {e}"], "log": _log(state, f"Key Insights Agent: FAILED ({e}).")}


# --------------------------------------------------------------------------
# Review Agent (generic, bound per-target via closures in graph.py)
# --------------------------------------------------------------------------
def make_review_node(target: str, source_field: str):
    """
    Returns a node function that reviews state[source_field] and records a
    score under review_scores[target]. `target` is one of
    "analysis" | "summary" | "citations" | "insights".
    """

    def _review(state: ResearchState) -> Dict[str, Any]:
        payload = state.get(source_field)
        scores = dict(state.get("review_scores", {}))
        feedback = dict(state.get("review_feedback", {}))

        if payload is None:
            # Upstream agent already failed -- record lowest score, don't call the LLM.
            scores[target] = 0
            feedback[target] = "Upstream agent failed to produce output."
            return {
                "review_scores": scores,
                "review_feedback": feedback,
                "log": _log(state, f"Review Agent: skipped review of '{target}' (no output to review)."),
            }

        system = (
            f"You are a strict quality reviewer for a '{target}' output produced by another AI agent, "
            "checking it against the original paper text for accuracy, completeness, and clarity. "
            "Score 1-10 (10=excellent). Be honest -- do not inflate scores. "
            "Respond with ONLY JSON: {score: int (1-10), feedback: str, approved: bool}"
        )
        user = (
            f"ORIGINAL PAPER EXCERPT:\n{state['paper_text'][:6000]}\n\n"
            f"AGENT OUTPUT TO REVIEW ('{target}'):\n{payload}"
        )
        try:
            result: ReviewResult = call_llm(system, user, ReviewResult)
            scores[target] = result.score
            feedback[target] = result.feedback
            return {
                "review_scores": scores,
                "review_feedback": feedback,
                "log": _log(
                    state,
                    f"Review Agent: '{target}' scored {result.score}/10 "
                    f"({'approved' if result.score >= QUALITY_THRESHOLD else 'needs revision'}).",
                ),
            }
        except LLMError as e:
            scores[target] = 0
            feedback[target] = f"Review failed: {e}"
            return {
                "review_scores": scores,
                "review_feedback": feedback,
                "errors": [f"review[{target}]: {e}"],
                "log": _log(state, f"Review Agent: FAILED reviewing '{target}' ({e})."),
            }

    return _review


def route_after_review(target: str):
    """
    Conditional-edge function: decide whether to retry the generating agent,
    or proceed, based on score vs threshold and the retry budget.
    Returns one of: "retry", "proceed"
    """

    def _route(state: ResearchState) -> str:
        score = state.get("review_scores", {}).get(target, 0)
        retries = dict(state.get("retry_counts", {}))
        current_retries = retries.get(target, 0)

        if score >= QUALITY_THRESHOLD:
            return "proceed"
        if current_retries >= MAX_RETRIES:
            logger.warning(
                "'%s' still below threshold (%d/10) after %d retries -- proceeding anyway.",
                target, score, current_retries,
            )
            return "proceed"
        return "retry"

    return _route


def make_retry_incrementer(target: str):
    """Small node inserted on the retry path to bump the retry counter before looping back."""

    def _increment(state: ResearchState) -> Dict[str, Any]:
        retries = dict(state.get("retry_counts", {}))
        retries[target] = retries.get(target, 0) + 1
        return {
            "retry_counts": retries,
            "log": _log(state, f"Boss Agent: retrying '{target}' (attempt {retries[target]}/{MAX_RETRIES})."),
        }

    return _increment


# --------------------------------------------------------------------------
# Boss Agent: combine everything into the final research brief
# --------------------------------------------------------------------------
def boss_combine(state: ResearchState) -> Dict[str, Any]:
    analysis = state.get("analysis") or {}
    summary = state.get("summary") or {}
    citations = state.get("citations") or {}
    insights = state.get("insights") or {}
    metadata = analysis.get("metadata", {})

    brief = {
        "paper_metadata": metadata,
        "research_analysis": {
            "problem_statement": analysis.get("problem_statement"),
            "methodology": analysis.get("methodology"),
            "experiments": analysis.get("experiments"),
            "key_findings": analysis.get("key_findings", []),
        },
        "executive_summary": summary.get("executive_summary"),
        "citations_and_references": citations.get("citations", []),
        "key_insights": {
            "takeaways": insights.get("takeaways", []),
            "practical_applications": insights.get("practical_applications", []),
            "limitations": insights.get("limitations", []),
        },
        "quality_control": {
            "review_scores": state.get("review_scores", {}),
            "review_feedback": state.get("review_feedback", {}),
            "retry_counts": state.get("retry_counts", {}),
        },
        "errors": state.get("errors", []),
    }
    return {
        "final_brief": brief,
        "log": _log(state, "Boss Agent: combined all approved outputs into final research brief."),
    }
