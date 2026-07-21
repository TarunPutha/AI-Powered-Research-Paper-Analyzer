"""
graph.py
--------
Wires the nodes from agents.py into the LangGraph state machine described in
the assignment:

    Input
      -> Boss Agent (start)
      -> Paper Analyzer -> Review -> [retry loop | proceed]
      -> (fan out, parallel) Summary Generator | Citation Extractor | Key Insights
             each -> its own Review -> [retry loop | proceed]
      -> (fan in) Boss Agent (combine)
      -> Output
"""

from langgraph.graph import StateGraph, END

from .agents import (
    boss_start,
    paper_analyzer,
    summary_generator,
    citation_extractor,
    key_insights,
    boss_combine,
    make_review_node,
    make_retry_incrementer,
    route_after_review,
)
from .state import ResearchState


def build_graph():
    g = StateGraph(ResearchState)

    # --- nodes ---
    g.add_node("boss_start", boss_start)

    g.add_node("paper_analyzer", paper_analyzer)
    g.add_node("review_analysis", make_review_node("analysis", "analysis"))
    g.add_node("retry_analysis", make_retry_incrementer("analysis"))

    g.add_node("summary_generator", summary_generator)
    g.add_node("review_summary", make_review_node("summary", "summary"))
    g.add_node("retry_summary", make_retry_incrementer("summary"))

    g.add_node("citation_extractor", citation_extractor)
    g.add_node("review_citations", make_review_node("citations", "citations"))
    g.add_node("retry_citations", make_retry_incrementer("citations"))

    g.add_node("key_insights", key_insights)
    g.add_node("review_insights", make_review_node("insights", "insights"))
    g.add_node("retry_insights", make_retry_incrementer("insights"))

    # defer=True: wait until ALL parallel branches (summary/citations/insights)
    # have reached this node in the current run before executing it once,
    # even though each branch may take a different number of retries.
    g.add_node("boss_combine", boss_combine, defer=True)


    # --- entry ---
    g.set_entry_point("boss_start")
    g.add_edge("boss_start", "paper_analyzer")

    # --- stage 1: analysis, gated before fan-out ---
    g.add_edge("paper_analyzer", "review_analysis")
    g.add_conditional_edges(
        "review_analysis",
        route_after_review("analysis"),
        {"retry": "retry_analysis", "proceed": "fan_out"},
    )
    g.add_edge("retry_analysis", "paper_analyzer")

    # LangGraph needs a real node to fan out from; use a tiny passthrough.
    g.add_node("fan_out", lambda state: {})
    g.add_edge("fan_out", "summary_generator")
    g.add_edge("fan_out", "citation_extractor")
    g.add_edge("fan_out", "key_insights")

    # --- stage 2a: summary ---
    g.add_edge("summary_generator", "review_summary")
    g.add_conditional_edges(
        "review_summary",
        route_after_review("summary"),
        {"retry": "retry_summary", "proceed": "boss_combine"},
    )
    g.add_edge("retry_summary", "summary_generator")

    # --- stage 2b: citations ---
    g.add_edge("citation_extractor", "review_citations")
    g.add_conditional_edges(
        "review_citations",
        route_after_review("citations"),
        {"retry": "retry_citations", "proceed": "boss_combine"},
    )
    g.add_edge("retry_citations", "citation_extractor")

    # --- stage 2c: insights ---
    g.add_edge("key_insights", "review_insights")
    g.add_conditional_edges(
        "review_insights",
        route_after_review("insights"),
        {"retry": "retry_insights", "proceed": "boss_combine"},
    )
    g.add_edge("retry_insights", "key_insights")

    # boss_combine has 3 incoming edges (fan-in) -> LangGraph waits for all
    # active branches to reach it in the same superstep before running once.
    g.add_edge("boss_combine", END)

    return g.compile()
