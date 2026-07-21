# AI-Powered Research Paper Analyzer

A multi-agent system, built with **LangGraph**, that reads an academic paper
and produces a structured research brief: problem/methodology/findings,
a 150–200 word executive summary, extracted citations, and practical
key-insights — all passed through an automated Review Agent with a
retry-until-quality loop.

Built for the Vilambo AI Agent Developer Intern technical assignment.

---

## 1. Architecture

See [`architecture.md`](architecture.md) for the full diagram and design notes.

```
Input (PDF/URL/text)
   -> Boss Agent (start)
   -> Paper Analyzer -> Review Agent -> [retry up to 2x if score < 7]
   -> fan out (parallel): Summary Generator | Citation Extractor | Key Insights
          each -> its own Review Agent -> [retry up to 2x if score < 7]
   -> Boss Agent (combine, waits for all 3 branches)
   -> Output: complete Research Brief (JSON + optional Markdown)
```

**Agents**

| Agent | Role |
|---|---|
| Boss Agent | Orchestrates the graph, initializes state, combines final outputs |
| Paper Analyzer (Sub-agent 1) | Extracts problem statement, methodology, experiments, key findings, metadata |
| Summary Generator (Sub-agent 2) | 150–200 word executive summary |
| Citation Extractor (Sub-agent 3) | Extracts citations + the context each is used in |
| Key Insights (Sub-agent 4, bonus) | Practical takeaways, applications, limitations |
| Review Agent | Generic reviewer reused for all 4 targets; scores 1–10, gates progress, drives retries (max 2 per agent) |

---

## 2. Project structure

```
research-paper-analyzer/
├── agents/
│   ├── state.py          # Shared LangGraph state schema
│   ├── schemas.py        # Pydantic schemas for structured LLM outputs
│   ├── llm_client.py      # Provider-agnostic LLM wrapper (OpenAI/Anthropic/mock) + retries
│   ├── pdf_utils.py       # PDF/URL/text ingestion + context-window management
│   ├── agents.py          # All agent node implementations
│   └── graph.py           # LangGraph wiring (nodes, conditional edges, fan-out/fan-in)
├── app_ui/
│   └── streamlit_app.py    # Optional bonus UI
├── sample_data/
│   ├── sample_paper.txt    # Sample input (synthetic paper, for offline testing)
│   ├── sample_paper.pdf    # Same paper as a real PDF, for testing PDF ingestion
│   ├── sample_output.json  # Example generated brief (mock mode)
│   └── sample_output.md    # Same, as Markdown
├── main.py                 # CLI entrypoint
├── requirements.txt
├── .env.example
├── .gitignore
└── architecture.md
```

---

## 3. Setup

```bash
git clone <your-repo-url>
cd research-paper-analyzer
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
```

Edit `.env`:

```env
LLM_PROVIDER=gemini        # or "openai", "anthropic", or "mock" (no key needed)
GEMINI_API_KEY=AIza...
GEMINI_MODEL=gemini-2.0-flash
```

> **Tip:** Leave `LLM_PROVIDER=mock` to run and demo the entire multi-agent
> workflow — orchestration, parallel fan-out, review scoring, retry loops —
> with zero API cost before wiring up real keys. Every file included in this
> repo (`sample_output.json`, etc.) was generated in mock mode. Switching to
> `openai`, `anthropic`, or `gemini` requires no code changes.

---

## 4. Usage

### CLI

```bash
# From a local PDF
python main.py --pdf path/to/paper.pdf --out results/brief.json --markdown

# From an arXiv (or any) PDF URL
python main.py --url https://arxiv.org/pdf/XXXX.XXXXX.pdf --out results/brief.json

# From plain text
python main.py --text path/to/paper.txt --out results/brief.json
```

Output: a JSON research brief (`--out`) and, with `--markdown`, a
human-readable `.md` version. The console also prints the full agent
workflow log (which agent ran, review scores, retries) and any non-fatal
errors.

### Try it immediately with the bundled sample (no API key needed)

```bash
python main.py --text sample_data/sample_paper.txt --out /tmp/brief.json --markdown
```

### Optional Web UI (Streamlit)

```bash
streamlit run app_ui/streamlit_app.py
```

Upload a PDF (or paste text / a PDF URL) and watch each agent run live, with
review scores and retry history shown in a "Quality Control" tab.

---

## 5. How the quality-control loop works

1. Each generating agent (Analyzer, Summary, Citations, Insights) produces a
   structured JSON output.
2. The **Review Agent** (one generic function, reused for all four) scores
   that output 1–10 against the original paper text and gives written
   feedback.
3. If score `< 7`: the workflow routes back to the same agent to regenerate,
   up to **2 retries** per agent (`MAX_RETRIES` in `agents/agents.py`).
4. If retries are exhausted, the pipeline proceeds anyway with the best
   available output rather than deadlocking — the final brief's
   `quality_control` section still records the true score, so nothing is
   silently hidden.
5. Analysis is reviewed and gated **before** fan-out (summary/citations/
   insights all depend on a trustworthy analysis). The other three run in
   parallel, each with its own independent review/retry loop.

---

## 6. Error handling

- **Provider errors** (rate limits, timeouts, 5xx): retried with exponential
  backoff (`tenacity`), up to 4 attempts, in `agents/llm_client.py`.
- **Malformed JSON / schema mismatch**: the client re-prompts the model once
  with the validation error included, before giving up.
- **PDF with no extractable text** (e.g. scanned/image-only): raises a clear
  error suggesting OCR or `--text` input, instead of failing silently.
- **Long papers**: `manage_context_window()` keeps the head (title/abstract/
  intro) and tail (conclusion/references) of the paper if it exceeds
  `MAX_PAPER_CHARS`, since that's where extraction-relevant information
  concentrates, rather than truncating from one end.
- **Upstream agent failure**: if a sub-agent's LLM call fails after retries,
  its Review Agent doesn't call the LLM at all — it records a `0` score with
  an explanatory note — and the failure surfaces in the final brief's
  `errors` array instead of crashing the whole run.

---

## 7. Known limitations

- PDF text extraction is text-layer based (`pdfplumber`); scanned/image-only
  PDFs need OCR first (not included, out of scope for this assignment).
- Very long papers are truncated (head+tail) to fit a single LLM call per
  agent rather than being chunked and map-reduced — a reasonable v1 trade-off
  for a paper-summarization tool, called out explicitly rather than hidden.
- Citation extraction relies on the LLM parsing reference-list formatting; it
  is not a dedicated bibliographic parser (e.g. GROBID) and may miss citation
  styles it hasn't seen in-text.
- `mock` provider output is intentionally generic/repetitive — it exists to
  prove the orchestration logic, not to produce real analysis. Real-quality
  output requires `LLM_PROVIDER=openai`, `anthropic`, or `gemini`.

---

## 8. Design decisions

- **LangGraph over CrewAI/n8n**: explicit state machine gives fine-grained
  control over the retry/quality-gate logic the assignment requires, and
  `defer=True` join nodes make the fan-out/fan-in requirement (parallel
  sub-agents, single combine step) straightforward and race-condition-free.
- **One generic Review Agent function**, not four copies, parameterized by
  target field — keeps the quality-control logic in one place.
- **Provider abstraction with a `mock` mode** — makes the whole system
  testable/demoable without spending API credits, and keeps the codebase
  provider-agnostic (OpenAI or Anthropic, swap via one env var).
