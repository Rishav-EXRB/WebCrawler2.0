"""Preprocessor node — extracts structured entities with metrics from verified documents.

Performs text cleaning and LLM-driven entity extraction. Instructs the LLM to identify
the underlying entities related to the user's query and their public metrics (funding, location, etc.).
Writes results to the `extracted_entities` MongoDB collection.
"""

from __future__ import annotations

import asyncio
import ast
import json
import os
import re
import time
from datetime import datetime, timezone
from typing import Any, Optional

from crawler.llm import replicate
from langchain_core.runnables import RunnableConfig
from motor.motor_asyncio import AsyncIOMotorClient

from crawler.config import Configuration
from crawler.cost_tracker import tracker
from crawler.models import ExtractedEntity
from crawler.state import State
from crawler.utils import clean_text as _clean_text

_client: AsyncIOMotorClient | None = None
_chroma_kb_cache: dict[tuple[str, str, int], Any] = {}


def _get_client() -> AsyncIOMotorClient:
    global _client
    if _client is None:
        uri = os.getenv("MONGO_URI", "mongodb://localhost:27017")
        if not uri.startswith(("mongodb://", "mongodb+srv://")):
            raise ValueError(f"[Preprocessor] MONGO_URI invalid: {uri!r}")
        _client = AsyncIOMotorClient(uri, serverSelectionTimeoutMS=5000)
    return _client


def _get_chroma_kb(configuration: Configuration):
    """Lazy-initialise a Chroma knowledge-base client for extracted entities."""
    if not configuration.enable_chroma_sink:
        return None

    key = (
        configuration.chroma_persist_dir,
        configuration.chroma_entity_collection,
        configuration.chroma_embedding_dim,
    )
    kb = _chroma_kb_cache.get(key)
    if kb is not None:
        return kb

    try:
        from crawler.vector import ChromaKnowledgeBase
    except ModuleNotFoundError as exc:
        if exc.name == "chromadb":
            raise RuntimeError(
                "Chroma sink is enabled but 'chromadb' is not installed. "
                "Install it with: pip install -r requirements-kb.txt"
            ) from exc
        raise

    kb = ChromaKnowledgeBase(
        persist_dir=configuration.chroma_persist_dir,
        collection_name=configuration.chroma_entity_collection,
        embedding_dimensions=configuration.chroma_embedding_dim,
    )
    _chroma_kb_cache[key] = kb
    return kb


_EXTRACT_PROMPT = """\
You are an expert data extraction analyst building a comparison engine.
Given the user's search query and the text of a webpage, extract all specific ENTITIES 
that match the intent of the search (e.g., if the user searches for "startup incubators in India", 
extract each incubator mentioned).

For each entity, extract relevant public METRICS as a flat dictionary of strings.
Example metrics: "Location", "Funding Amount", "Equity Taken", "Industries", "Notable Startups".

Return a JSON array of objects. Each object MUST have exactly these keys:
- "name": String (Entity name)
- "description": String (1-2 sentence description)
- "metrics": Object (Key-value pairs of extracted metrics/data points. Keys should be Title Case.)
- "priority_score": Float 0.0-1.0 (How well this entity matches the user's core intent)

User query: {query}

Document Content (chunk {chunk_index}/{chunk_total}, max ~5000 chars):
{content}

Return ONLY the JSON array, no markdown brackets ```json, no explanation. If no relevant entities are found, return an empty array [].
"""

_MAX_CHARS_PER_CHUNK = 5000
_CHUNK_OVERLAP = 500
_MAX_CHUNKS_PER_DOC = 8


def _chunk_text(text: str) -> list[str]:
    content = (text or "").strip()
    if not content:
        return []
    if len(content) <= _MAX_CHARS_PER_CHUNK:
        return [content]

    chunks: list[str] = []
    start = 0
    n = len(content)

    while start < n and len(chunks) < _MAX_CHUNKS_PER_DOC:
        end = min(n, start + _MAX_CHARS_PER_CHUNK)

        if end < n:
            boundary = content.rfind(" ", start + int(_MAX_CHARS_PER_CHUNK * 0.7), end)
            if boundary > start:
                end = boundary

        chunk = content[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end >= n:
            break

        next_start = max(0, end - _CHUNK_OVERLAP)
        if next_start <= start:
            next_start = end
        start = next_start

    return chunks


def _strip_code_fences(raw: str) -> str:
    cleaned = (raw or "").strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines:
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()
    return cleaned


def _coerce_entities_payload(parsed: Any) -> list[dict[str, Any]] | None:
    if isinstance(parsed, list):
        return [item for item in parsed if isinstance(item, dict)]

    if isinstance(parsed, dict):
        if "name" in parsed:
            return [parsed]

        for key in ("entities", "results", "items", "data"):
            candidate = parsed.get(key)
            if isinstance(candidate, list):
                return [item for item in candidate if isinstance(item, dict)]

    return None


def _try_json_loads(payload: str) -> Any:
    candidates = [payload]
    candidates.append(re.sub(r",(\s*[}\]])", r"\1", payload))

    for cand in candidates:
        try:
            return json.loads(cand)
        except json.JSONDecodeError:
            pass

    # Fallback for "python-like" dict/list output.
    py_like = payload
    py_like = re.sub(r"\btrue\b", "True", py_like)
    py_like = re.sub(r"\bfalse\b", "False", py_like)
    py_like = re.sub(r"\bnull\b", "None", py_like)
    try:
        return ast.literal_eval(py_like)
    except Exception:
        return None


def _extract_balanced_objects(text: str) -> list[str]:
    objects: list[str] = []
    depth = 0
    start = -1
    in_string = False
    escaped = False

    for idx, ch in enumerate(text):
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue

        if ch == '"':
            in_string = True
            continue

        if ch == "{":
            if depth == 0:
                start = idx
            depth += 1
            continue

        if ch == "}" and depth > 0:
            depth -= 1
            if depth == 0 and start >= 0:
                objects.append(text[start : idx + 1])
                start = -1

    return objects


def _parse_entities_response(raw_text: str) -> list[dict[str, Any]]:
    cleaned = _strip_code_fences(raw_text)
    if not cleaned:
        return []

    candidates: list[str] = [cleaned]
    left_bracket = cleaned.find("[")
    right_bracket = cleaned.rfind("]")
    if left_bracket >= 0 and right_bracket > left_bracket:
        candidates.insert(0, cleaned[left_bracket : right_bracket + 1])

    left_brace = cleaned.find("{")
    right_brace = cleaned.rfind("}")
    if left_brace >= 0 and right_brace > left_brace:
        candidates.append(cleaned[left_brace : right_brace + 1])

    for candidate in candidates:
        parsed = _try_json_loads(candidate)
        entities = _coerce_entities_payload(parsed)
        if entities is not None:
            return entities

    recovered: list[dict[str, Any]] = []
    for obj_str in _extract_balanced_objects(cleaned):
        parsed = _try_json_loads(obj_str)
        if isinstance(parsed, dict):
            recovered.append(parsed)
    return recovered


async def preprocess(
    state: State, config: Optional[RunnableConfig] = None
) -> dict[str, Any]:
    """Extract structured entities from verified documents."""
    configuration = Configuration.from_runnable_config(config)

    extracted: list[ExtractedEntity] = []
    entity_aggregator: dict[str, ExtractedEntity] = {}

    for src in state.verified_sources:
        clean_content = _clean_text(src.content)
        chunks = _chunk_text(clean_content)
        if not chunks:
            continue

        for idx, chunk in enumerate(chunks, start=1):
            prompt = _EXTRACT_PROMPT.format(
                query=state.user_query,
                chunk_index=idx,
                chunk_total=len(chunks),
                content=chunk,
            )

            t0 = time.time()
            try:
                output = replicate.run(
                    configuration.model,
                    input={
                        "prompt": prompt,
                        "max_tokens": 1200,
                        "temperature": 0.1,
                        "system_prompt": "Return strict JSON only: a JSON array of entity objects.",
                    },
                )
                raw_text = "".join(str(piece) for piece in output)
                latency = time.time() - t0

                input_tokens = len(prompt) // 4
                output_tokens = len(raw_text) // 4
                tracker.record(
                    node="preprocessor",
                    model=configuration.model,
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    latency_s=latency,
                )

                entities_data = _parse_entities_response(raw_text)
                if not entities_data:
                    continue

                for data in entities_data:
                    if not isinstance(data, dict):
                        continue

                    name = str(data.get("name", "Unknown Entity")).strip()
                    norm_name = name.lower()
                    if not norm_name:
                        continue

                    desc = str(data.get("description", "")).strip()
                    raw_metrics = data.get("metrics", {})
                    if isinstance(raw_metrics, dict):
                        metrics = {
                            str(k).strip(): str(v).strip()
                            for k, v in raw_metrics.items()
                            if str(k).strip() and str(v).strip()
                        }
                    else:
                        metrics = {}

                    try:
                        priority = float(data.get("priority_score", 0.5))
                    except Exception:
                        priority = 0.5
                    priority = max(0.0, min(1.0, priority))

                    if norm_name in entity_aggregator:
                        existing = entity_aggregator[norm_name]
                        if priority > existing.priority_score:
                            existing.priority_score = priority

                        if len(desc) > len(existing.description):
                            existing.description = desc

                        if src.url not in existing.source_url:
                            existing.source_url += f", {src.url}"

                        for k, v in metrics.items():
                            if k in existing.metrics:
                                if str(v) not in str(existing.metrics[k]):
                                    existing.metrics[k] = f"{existing.metrics[k]} | {v}"
                            else:
                                existing.metrics[k] = v
                    else:
                        entity_aggregator[norm_name] = ExtractedEntity(
                            name=name,
                            description=desc,
                            metrics=metrics,
                            source_url=src.url,
                            priority_score=priority,
                            original_content=clean_content,
                        )
            except Exception as exc:
                print(
                    f"[Preprocessor] Failed extraction for {src.url} "
                    f"(chunk {idx}/{len(chunks)}): {exc}"
                )

    # Transfer aggregated entities to the final list
    extracted = list(entity_aggregator.values())

    entity_vector_ids: list[str] = []

    async def _write_mongo_entities() -> None:
        if not extracted:
            return
        try:
            client = _get_client()
            db = client[configuration.mongo_db_name]
            proc_col = db["extracted_entities"]
            now = datetime.now(timezone.utc)
            operations = [{"name": entity.name, **entity.model_dump(), "session_id": state.session_id, "updated_at": now, "created_at": now} for entity in extracted]
            if operations:
                await proc_col.insert_many(operations)
        except Exception as exc:
            print(f"[Preprocessor] MongoDB write skipped: {exc}")

    async def _write_chroma_entities() -> list[str]:
        kb = _get_chroma_kb(configuration)
        if kb is None or not extracted:
            return []
        return await asyncio.to_thread(
            kb.upsert_extracted_entities,
            extracted,
            session_id=state.session_id,
            user_query=state.user_query,
        )

    if extracted:
        try:
            if configuration.enable_chroma_sink:
                _, entity_vector_ids = await asyncio.gather(
                    _write_mongo_entities(),
                    _write_chroma_entities(),
                )
            else:
                await _write_mongo_entities()
        except Exception as exc:
            print(f"[Preprocessor] Storage write failed: {exc}. Continuing.")

    # ── Attach cost summary to state ─────────────────────
    cost_summary = tracker.get_summary()

    print(
        "[Preprocessor] Extracted "
        f"{len(extracted)} distinct entities, indexed {len(entity_vector_ids)} vectors."
    )
    tracker.print_report()

    return {
        "extracted_entities": extracted,
        "entity_vector_ids": entity_vector_ids,
        "cost_summary": cost_summary,
    }
