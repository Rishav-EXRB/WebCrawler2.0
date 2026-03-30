"""Source passthrough node.

Converts URL-verified crawled docs into VerifiedSource records without
additional credibility/relevance rejection.
"""

from __future__ import annotations

from typing import Any, Optional

from langchain_core.runnables import RunnableConfig

from crawler.models import VerifiedSource
from crawler.state import State


async def pass_through_sources(
    state: State, config: Optional[RunnableConfig] = None
) -> dict[str, Any]:
    verified = [
        VerifiedSource(
            url=doc.url,
            content=doc.content,
            credibility_score=1.0,
            relevance_score=max(0.0, min(1.0, float(doc.relevance_score or 0.8))),
            is_trusted=False,
        )
        for doc in state.crawled_docs
    ]

    print(f"[SourcePassThrough] Forwarded {len(verified)} URL-verified sources.")
    return {"verified_sources": verified}
