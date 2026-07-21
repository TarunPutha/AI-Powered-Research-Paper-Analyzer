# Architecture

```mermaid
flowchart TD
    IN["Input: Research Paper (PDF / URL / text)"] --> BS["Boss Agent: start<br/>initializes state, delegates"]

    BS --> PA["Sub-Agent 1: Paper Analyzer<br/>problem, methodology, experiments, findings"]
    PA --> RA{"Review Agent<br/>score analysis 1-10"}
    RA -- "score < 7 and retries < 2" --> PA
    RA -- "score >= 7 (or retries exhausted)" --> FO["fan out"]

    FO --> SG["Sub-Agent 2: Summary Generator<br/>150-200 word executive summary"]
    FO --> CE["Sub-Agent 3: Citation Extractor<br/>citations + context"]
    FO --> KI["Sub-Agent 4: Key Insights (bonus)<br/>takeaways + applications + limitations"]

    SG --> RS{"Review Agent<br/>score summary"}
    RS -- retry --> SG
    RS -- approved --> BC

    CE --> RC{"Review Agent<br/>score citations"}
    RC -- retry --> CE
    RC -- approved --> BC

    KI --> RI{"Review Agent<br/>score insights"}
    RI -- retry --> KI
    RI -- approved --> BC

    BC["Boss Agent: combine<br/>(waits for all 3 branches)"] --> OUT["Output: Complete Research Brief<br/>metadata + analysis + summary + citations + insights + QC report"]
```

## Notes on the implementation

- **State machine**: built with LangGraph's `StateGraph`. All agents read/write
  a single shared `ResearchState` (see `agents/state.py`).
- **Fan-out / fan-in**: after the Paper Analyzer is approved, three branches
  (Summary, Citations, Insights) run as parallel LangGraph nodes. Each has its
  own Review Agent instance and its own retry loop, so one branch retrying
  doesn't block the others. `boss_combine` is registered with `defer=True`,
  which tells LangGraph to wait until *all three* branches have finished
  (however many retries each took) before running the combiner exactly once.
- **Review Agent** (`agents/agents.py::make_review_node`) is a single generic
  function reused for all four targets (`analysis`, `summary`, `citations`,
  `insights`) rather than four separate copies — it's parameterized by which
  state field it reviews.
- **Retry loop**: `route_after_review()` is a LangGraph conditional edge. If
  score < 7 and the per-target retry budget (default 2) isn't exhausted, it
  routes back to the generating agent; otherwise it proceeds anyway (so the
  pipeline never deadlocks on a stubborn low score).
- **Structured outputs**: every agent is forced to answer in JSON validated
  against a Pydantic schema (`agents/schemas.py`). Invalid JSON triggers one
  local self-correction retry before falling back to the provider retry logic.
