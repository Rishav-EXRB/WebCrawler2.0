"""In-code Structurer node.

Builds ``StructuredResult`` objects directly from extracted entities.
"""

from __future__ import annotations

from typing import Any, Optional

from langchain_core.runnables import RunnableConfig

from crawler.models import CitationMetadata, StructuredResult
from crawler.state import State


def _split_sources(raw: str) -> list[str]:
    values = [s.strip() for s in (raw or "").split(",") if s.strip()]
    return list(dict.fromkeys(values))


async def build_structured_results(
    state: State, config: Optional[RunnableConfig] = None
) -> dict[str, Any]:
    if not state.extracted_entities:
        print("[InCodeStructurer] No extracted entities available.")
        return {"structured_results": []}

    by_name: dict[str, StructuredResult] = {}

    for entity in state.extracted_entities:
        name = (entity.name or "").strip()
        if not name:
            continue

        norm = name.lower()
        props = {
            str(k).strip(): str(v).strip()
            for k, v in (entity.metrics or {}).items()
            if str(k).strip() and str(v).strip()
        }
        sources = _split_sources(entity.source_url)

        citations = {
            key: CitationMetadata(
                value=value,
                evidence="",
                source=sources[0] if sources else "",
            )
            for key, value in props.items()
        }

        if norm not in by_name:
            by_name[norm] = StructuredResult(
                name=name,
                entity_type="Entity",
                description=entity.description or "",
                properties=props,
                relationships=[],
                citations=citations,
                source_urls=sources,
                priority_score=float(entity.priority_score),
            )
            continue

        existing = by_name[norm]
        if len(entity.description or "") > len(existing.description or ""):
            existing.description = entity.description or ""

        existing.priority_score = max(existing.priority_score, float(entity.priority_score))

        for k, v in props.items():
            if k not in existing.properties:
                existing.properties[k] = v
                existing.citations[k] = citations[k]
            elif v and v.lower() not in existing.properties[k].lower():
                existing.properties[k] = f"{existing.properties[k]} | {v}"

        combined = list(dict.fromkeys(existing.source_urls + sources))
        existing.source_urls = combined

    results = sorted(by_name.values(), key=lambda r: (r.priority_score, r.name.lower()), reverse=True)

    print(f"[InCodeStructurer] Built {len(results)} structured results from extracted entities.")
    return {"structured_results": results}
