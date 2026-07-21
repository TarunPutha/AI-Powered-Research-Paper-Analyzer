"""
llm_client.py
--------------
One small wrapper so every agent calls `call_llm(system, user, schema)` the
same way, regardless of which provider is configured. Handles:
  - JSON-mode / structured-output enforcement (via pydantic validation)
  - Retry with exponential backoff on transient errors / rate limits
  - Provider switch via LLM_PROVIDER env var: "openai" | "anthropic" | "gemini" | "mock"

The "mock" provider needs no API key and no network access. It returns
schema-valid canned data derived from the input, so the whole LangGraph
workflow can be built, run, and demoed end-to-end before you ever spend a
cent on API calls. Flip LLM_PROVIDER to "openai", "anthropic", or "gemini"
and add a key to go live -- nothing else in the codebase changes.
"""

import json
import logging
import os
import re
import threading
import time
from typing import Type, TypeVar

from pydantic import BaseModel, ValidationError
from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception_type,
)

logger = logging.getLogger("agents.llm_client")

T = TypeVar("T", bound=BaseModel)

PROVIDER = os.getenv("LLM_PROVIDER", "mock").lower()
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
ANTHROPIC_MODEL = os.getenv("ANTHROPIC_MODEL", "claude-haiku-4-5-20251001")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.0-flash-lite")

# --------------------------------------------------------------------------
# Global rate limiter.
# --------------------------------------------------------------------------
# LangGraph runs the summary/citations/insights branches in parallel, and
# with retries this project can fire several LLM calls within the same
# second. Free-tier Gemini keys are often capped at just 5 requests/minute,
# so a burst of parallel calls causes an immediate wave of 429s. This forces
# a minimum spacing between calls (across all threads) so the pipeline stays
# under quota instead of hammering the API and retrying into more 429s.
_rate_lock = threading.Lock()
_last_call_ts = 0.0
_DEFAULT_MIN_INTERVAL = "13" if PROVIDER == "gemini" else "0"
MIN_CALL_INTERVAL = float(os.getenv("LLM_MIN_CALL_INTERVAL_SECONDS", _DEFAULT_MIN_INTERVAL))


def _throttle():
    global _last_call_ts
    if MIN_CALL_INTERVAL <= 0:
        return
    with _rate_lock:
        now = time.monotonic()
        wait = MIN_CALL_INTERVAL - (now - _last_call_ts)
        if wait > 0:
            logger.info("Rate limiter: waiting %.1fs before next LLM call (quota protection).", wait)
            time.sleep(wait)
        _last_call_ts = time.monotonic()


class LLMError(Exception):
    """Raised after all retries are exhausted."""


def _extract_json(raw: str) -> dict:
    """LLMs sometimes wrap JSON in ```json fences or add stray text. Strip that."""
    raw = raw.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", raw, re.DOTALL)
    if fence:
        raw = fence.group(1).strip()
    return json.loads(raw)


class RetryableAPIError(Exception):
    """Wraps provider-specific transient errors so tenacity can catch one type."""


@retry(
    reraise=True,
    stop=stop_after_attempt(4),
    wait=wait_exponential(multiplier=1, min=1, max=20),
    retry=retry_if_exception_type(RetryableAPIError),
)
def _call_openai(system: str, user: str) -> str:
    from openai import OpenAI, APIError, APITimeoutError, RateLimitError

    client = OpenAI()
    try:
        resp = client.chat.completions.create(
            model=OPENAI_MODEL,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            response_format={"type": "json_object"},
            temperature=0.2,
        )
        return resp.choices[0].message.content
    except (RateLimitError, APITimeoutError) as e:
        raise RetryableAPIError(str(e)) from e
    except APIError as e:
        # 5xx from OpenAI is worth retrying, 4xx (bad request) is not
        if getattr(e, "status_code", 500) >= 500:
            raise RetryableAPIError(str(e)) from e
        raise


@retry(
    reraise=True,
    stop=stop_after_attempt(4),
    wait=wait_exponential(multiplier=1, min=1, max=20),
    retry=retry_if_exception_type(RetryableAPIError),
)
def _call_anthropic(system: str, user: str) -> str:
    import anthropic

    client = anthropic.Anthropic()
    try:
        resp = client.messages.create(
            model=ANTHROPIC_MODEL,
            max_tokens=2000,
            system=system + "\nRespond with ONLY valid JSON. No prose, no markdown fences.",
            messages=[{"role": "user", "content": user}],
        )
        return resp.content[0].text
    except anthropic.RateLimitError as e:
        raise RetryableAPIError(str(e)) from e
    except anthropic.APIStatusError as e:
        if e.status_code >= 500:
            raise RetryableAPIError(str(e)) from e
        raise


@retry(
    reraise=True,
    stop=stop_after_attempt(4),
    wait=wait_exponential(multiplier=1, min=1, max=20),
    retry=retry_if_exception_type(RetryableAPIError),
)
def _call_gemini(system: str, user: str) -> str:
    from google import genai
    from google.genai import types
    from google.genai.errors import ClientError, ServerError

    client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
    try:
        resp = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=user,
            config=types.GenerateContentConfig(
                system_instruction=system,
                response_mime_type="application/json",
                temperature=0.2,
            ),
        )
        return resp.text
    except ServerError as e:
        raise RetryableAPIError(str(e)) from e
    except ClientError as e:
        # 429 = rate limited, worth retrying; other 4xx are not
        if getattr(e, "code", 400) == 429:
            raise RetryableAPIError(str(e)) from e
        raise


def _call_mock(system: str, user: str, schema: Type[T]) -> str:
    """Deterministic offline stand-in so the graph is fully testable without a key."""
    name = schema.__name__
    text_sample = (user[:180] + "...") if len(user) > 180 else user

    if name == "AnalysisResult":
        data = {
            "problem_statement": "The paper addresses [mock] an identified gap based on the provided text.",
            "methodology": "The authors [mock] use an experimental / analytical approach described in the source text.",
            "experiments": "Experiments [mock] were run to validate the proposed approach against baselines.",
            "key_findings": [
                "Finding 1 [mock]: proposed method outperforms baseline.",
                "Finding 2 [mock]: results are consistent across settings.",
            ],
            "metadata": {
                "title": "Mock Extracted Title",
                "authors": ["A. Author", "B. Author"],
                "year": "2025",
                "venue": "Mock Venue",
            },
        }
    elif name == "SummaryResult":
        summary = (
            "This paper [mock summary] presents a method to address a research problem, "
            "describes its methodology and experimental setup, and reports results showing "
            "improvement over prior baselines. The approach is evaluated across multiple "
            "settings, demonstrating consistency and practical relevance. The authors discuss "
            "implications of the findings and outline directions for future work, positioning "
            "the contribution within the broader research landscape. Overall, the work offers "
            "a clear problem framing, a reproducible approach, and measurable results that "
            "support its central claims, making it a useful reference for related research."
        )
        data = {"executive_summary": summary, "word_count": len(summary.split())}
    elif name == "CitationsResult":
        data = {
            "citations": [
                {"text": "Smith et al., 2021 [mock]", "context": "Related baseline method"},
                {"text": "Jones & Lee, 2020 [mock]", "context": "Prior evaluation benchmark"},
            ],
            "total_found": 2,
        }
    elif name == "KeyInsightsResult":
        data = {
            "takeaways": ["Key takeaway 1 [mock]", "Key takeaway 2 [mock]"],
            "practical_applications": ["Application area 1 [mock]"],
            "limitations": ["Limitation noted in mock mode."],
        }
    elif name == "ReviewResult":
        data = {"score": 8, "feedback": f"Looks reasonable given input: {text_sample}", "approved": True}
    else:
        raise LLMError(f"No mock handler for schema {name}")

    return json.dumps(data)


def call_llm(system: str, user: str, schema: Type[T]) -> T:
    """
    Call the configured provider, parse+validate the JSON response against
    `schema`, and return a validated pydantic instance. Retries transient
    provider errors; retries once locally if JSON/validation fails by asking
    the model to correct itself.
    """
    attempts_left = 2
    last_err = None
    local_user = user

    while attempts_left > 0:
        attempts_left -= 1
        try:
            _throttle()
            if PROVIDER == "openai":
                raw = _call_openai(system, local_user)
            elif PROVIDER == "anthropic":
                raw = _call_anthropic(system, local_user)
            elif PROVIDER == "gemini":
                raw = _call_gemini(system, local_user)
            elif PROVIDER == "mock":
                raw = _call_mock(system, local_user, schema)
            else:
                raise LLMError(f"Unknown LLM_PROVIDER '{PROVIDER}'")

            parsed = _extract_json(raw)
            return schema(**parsed)

        except (json.JSONDecodeError, ValidationError) as e:
            last_err = e
            logger.warning("Schema/JSON validation failed (%s). Asking model to correct itself.", e)
            local_user = (
                user
                + f"\n\nYour previous response was invalid JSON or did not match the "
                f"required schema ({schema.__name__}). Error: {e}. "
                f"Return ONLY valid JSON matching the schema this time."
            )
        except RetryableAPIError as e:
            last_err = e
            logger.error("Provider error after retries: %s", e)
            break
        except Exception as e:  # noqa: BLE001 - surface any provider-specific error
            last_err = e
            logger.error("Unexpected LLM error: %s", e)
            break

    raise LLMError(f"LLM call failed after retries: {last_err}")