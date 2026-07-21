"""
Shared state that flows through every node in the LangGraph.
Each node reads what it needs and only writes the keys it owns, so parallel
branches (summary / citations / insights) never collide when LangGraph merges
their outputs after a fan-out.
"""

import operator
from typing import Annotated, Any, Dict, List, Optional, TypedDict


def merge_dicts(left: Dict[str, Any], right: Dict[str, Any]) -> Dict[str, Any]:
    """Reducer: shallow-merge two dicts. Used when parallel branches (summary/
    citations/insights) each write their own key to the same shared dict field
    in the same LangGraph superstep."""
    merged = dict(left or {})
    merged.update(right or {})
    return merged


class ResearchState(TypedDict, total=False):
    # ---- input ----
    paper_text: str
    source: str  # file path or URL, for logging

    # ---- Paper Analyzer agent ----
    analysis: Optional[Dict[str, Any]]

    # ---- Summary Generator agent ----
    summary: Optional[Dict[str, Any]]

    # ---- Citation Extractor agent ----
    citations: Optional[Dict[str, Any]]

    # ---- Key Insights agent (bonus) ----
    insights: Optional[Dict[str, Any]]

    # ---- Review Agent bookkeeping ----
    # Annotated with a merge reducer because parallel branches can each write
    # to these dicts in the same superstep (e.g. review_summary and
    # review_citations both finishing at once).
    review_scores: Annotated[Dict[str, int], merge_dicts]
    review_feedback: Annotated[Dict[str, str], merge_dicts]
    retry_counts: Annotated[Dict[str, int], merge_dicts]

    # ---- Boss Agent ----
    final_brief: Optional[Dict[str, Any]]
    # Annotated with operator.add (list concat) because multiple parallel
    # nodes can append to these in the same superstep.
    errors: Annotated[List[str], operator.add]
    log: Annotated[List[str], operator.add]
