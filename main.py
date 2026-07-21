#!/usr/bin/env python3
"""
main.py — CLI entrypoint.

Usage:
    python main.py --pdf path/to/paper.pdf
    python main.py --url https://arxiv.org/pdf/xxxx.xxxxx.pdf
    python main.py --text path/to/paper.txt
    python main.py --pdf paper.pdf --out results/brief.json

Requires a .env file (see .env.example) or exported environment variables:
    LLM_PROVIDER=openai|anthropic|gemini|mock
    OPENAI_API_KEY=...        (if using openai)
    ANTHROPIC_API_KEY=...     (if using anthropic)
    GEMINI_API_KEY=...        (if using gemini)
"""

import argparse
import json
import logging
import os
import sys

from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("main")


def main():
    parser = argparse.ArgumentParser(description="AI-Powered Research Paper Analyzer")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--pdf", help="Path to a local PDF file")
    group.add_argument("--url", help="URL to a PDF (e.g. arXiv link)")
    group.add_argument("--text", help="Path to a plain-text file containing the paper")
    parser.add_argument("--out", default="output_brief.json", help="Where to write the JSON research brief")
    parser.add_argument("--markdown", action="store_true", help="Also write a human-readable Markdown brief")
    args = parser.parse_args()

    from agents.pdf_utils import load_paper_text
    from agents.graph import build_graph

    logger.info("Loading paper...")
    try:
        if args.pdf:
            paper_text = load_paper_text(pdf_path=args.pdf)
            source = args.pdf
        elif args.url:
            paper_text = load_paper_text(url=args.url)
            source = args.url
        else:
            with open(args.text, "r", encoding="utf-8") as f:
                paper_text = load_paper_text(text=f.read())
            source = args.text
    except Exception as e:  # noqa: BLE001
        logger.error("Failed to load paper: %s", e)
        sys.exit(1)

    logger.info("Paper loaded (%d chars). Building agent graph...", len(paper_text))
    graph = build_graph()

    logger.info("Running multi-agent workflow (provider=%s)...", os.getenv("LLM_PROVIDER", "mock"))
    result = graph.invoke({"paper_text": paper_text, "source": source})

    brief = result.get("final_brief", {})
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(brief, f, indent=2)
    logger.info("Research brief written to %s", args.out)

    if args.markdown:
        md_path = os.path.splitext(args.out)[0] + ".md"
        with open(md_path, "w", encoding="utf-8") as f:
            f.write(brief_to_markdown(brief))
        logger.info("Markdown brief written to %s", md_path)

    print("\n----- WORKFLOW LOG -----")
    for line in result.get("log", []):
        print(" •", line)

    if result.get("errors"):
        print("\n----- ERRORS (non-fatal, review used fallback/defaults) -----")
        for err in result["errors"]:
            print(" !", err)


def brief_to_markdown(brief: dict) -> str:
    meta = brief.get("paper_metadata") or {}
    analysis = brief.get("research_analysis") or {}
    qc = brief.get("quality_control") or {}

    lines = [
        f"# Research Brief: {meta.get('title') or 'Unknown Title'}",
        "",
        f"**Authors:** {', '.join(meta.get('authors') or []) or 'Unknown'}  ",
        f"**Year:** {meta.get('year') or 'Unknown'}  **Venue:** {meta.get('venue') or 'Unknown'}",
        "",
        "## Executive Summary",
        brief.get("executive_summary") or "_(not generated — see errors below)_",
        "",
        "## Research Analysis",
        f"**Problem Statement:** {analysis.get('problem_statement') or '_(not generated)_'}",
        "",
        f"**Methodology:** {analysis.get('methodology') or '_(not generated)_'}",
        "",
        f"**Experiments:** {analysis.get('experiments') or '_(not generated)_'}",
        "",
        "**Key Findings:**",
    ]
    for finding in (analysis.get("key_findings") or []):
        lines.append(f"- {finding}")

    lines += ["", "## Citations & References"]
    for c in (brief.get("citations_and_references") or []):
        ctx = f" — {c.get('context')}" if c.get("context") else ""
        lines.append(f"- {c.get('text')}{ctx}")

    insights = brief.get("key_insights") or {}
    lines += ["", "## Key Insights", "**Takeaways:**"]
    for t in (insights.get("takeaways") or []):
        lines.append(f"- {t}")
    lines += ["", "**Practical Applications:**"]
    for a in (insights.get("practical_applications") or []):
        lines.append(f"- {a}")
    lines += ["", "**Limitations:**"]
    for l in (insights.get("limitations") or []):
        lines.append(f"- {l}")

    lines += ["", "## Quality Control", f"Review scores: {qc.get('review_scores') or {}}",
               f"Retry counts: {qc.get('retry_counts') or {}}"]

    if brief.get("errors"):
        lines += ["", "## Errors", *[f"- {e}" for e in brief['errors']]]

    return "\n".join(lines)


if __name__ == "__main__":
    main()