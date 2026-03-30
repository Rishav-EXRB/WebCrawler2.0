"""Intent Parser node — extracts search queries AND target metrics from user input.

Also detects top_n requests ("top 10", "best 5") and generates queries that
target individual entity detail pages — not just list/overview pages.
"""

from __future__ import annotations

import json
import re
import time
from typing import Any, Optional

from crawler.llm import replicate
from langchain_core.runnables import RunnableConfig

from crawler.config import Configuration
from crawler.cost_tracker import tracker
from crawler.models import SearchQuery
from crawler.state import State


def _extract_top_n(text: str) -> int | None:
    """Extract 'top N' or 'best N' from query text."""
    m = re.search(r"\b(?:top|best|rank(?:ing)?|list)\s+(\d+)\b", text, re.IGNORECASE)
    if m:
        return int(m.group(1))
    return None


_SYSTEM_PROMPT = """\
You are a search-query generation expert for a web research pipeline.

Given a user's ranking/research question, return a JSON object with:
1. "target_metrics": list of 3-6 measurable criteria relevant to ranking these entities
2. "search_queries": list of 6-10 search queries with varied angles

Each search query MUST be a JSON object with:
- "query"       : specific search string — target INDIVIDUAL ENTITY pages
- "topic"       : what this query is looking for
- "preferences" : list of preferences
- "priority"    : "low", "medium", or "high"

Return ONLY valid JSON, no markdown, no explanation.
"""


async def parse_intent(
    state: State, config: Optional[RunnableConfig] = None
) -> dict[str, Any]:

    configuration = Configuration.from_runnable_config(config)

    if not state.user_query.strip():
        print("[IntentParser] Empty user_query received; skipping query generation.")
        return {"search_queries": [], "target_metrics": []}

    # First pass — full intent parsing
    prompt = f"{_SYSTEM_PROMPT}\n\nUser question:\n{state.user_query}"

    t0 = time.time()

    try:
        output = replicate.run(
            configuration.model,
            input={"prompt": prompt, "max_tokens": 2048, "temperature": 0.6},
        )

        raw_text = "".join(str(c) for c in output)

        tracker.record(
            node="intent_parser",
            model=configuration.model,
            input_tokens=len(prompt) // 4,
            output_tokens=len(raw_text) // 4,
            latency_s=time.time() - t0,
        )

        cleaned = raw_text.strip()

        if cleaned.startswith("```"):
            cleaned = cleaned.split("\n", 1)[1].rsplit("```", 1)[0]

        idx = cleaned.find("{")
        if idx != -1:
            cleaned = cleaned[idx:]

        parsed = json.loads(cleaned)

        target_metrics: list[str] = parsed.get("target_metrics", [])
        query_dicts: list[dict] = parsed.get("search_queries", [])

        if not query_dicts and isinstance(parsed, list):
            query_dicts = parsed

    except Exception as exc:

        print(f"[IntentParser] Parse failed: {exc}. Using fallback.")

        target_metrics = []

        query_dicts = [
            {
                "query": state.user_query,
                "topic": state.user_query,
                "preferences": [],
                "priority": "high",
            }
        ]

    queries = [SearchQuery(**q) for q in query_dicts if isinstance(q, dict)]

    detected_top_n = _extract_top_n(state.user_query)

    print(f"[IntentParser] {len(queries)} queries, {len(target_metrics)} metrics")

    if detected_top_n:
        print(f"[IntentParser] Detected top_n={detected_top_n}")

    for q in queries[:5]:
        print(f"  -> {q.query} (priority={q.priority})")

    result: dict[str, Any] = {
        "search_queries": queries,
        "target_metrics": target_metrics,
    }

    return result
