"""LangGraph StateGraph — ranking-centric pipeline.

Flow:
  START -> intent_parser -> url_discovery
        ->(URLs?)-> url_relevance_filter
        ->(relevant URLs?) -> web_crawler
        ->(docs?) -> url_verifier
        -> source_passthrough
        ->(verified sources?) -> mongo_logger (+ preprocessor)
        -> incode_structurer -> END
"""

from __future__ import annotations

from typing import Literal

from langgraph.graph import StateGraph

from crawler.config import Configuration
from crawler.state import InputState, OutputState, State

from crawler.nodes.intent_parser import parse_intent
from crawler.nodes.url_discovery import discover_urls
from crawler.nodes.url_relevance_filter import filter_relevant_urls
from crawler.nodes.web_crawler import crawl_pages
from crawler.nodes.url_verifier import verify_urls
from crawler.nodes.source_passthrough import pass_through_sources
from crawler.nodes.mongo_logger import log_to_mongo
from crawler.nodes.preprocessor import preprocess
from crawler.nodes.incode_structurer import build_structured_results


def route_after_discovery(state: State) -> Literal["url_relevance_filter", "__end__"]:
    if state.discovered_urls:
        return "url_relevance_filter"
    print("[Router] No URLs discovered — ending pipeline.")
    return "__end__"


def route_after_relevance(state: State) -> Literal["web_crawler", "__end__"]:
    if state.discovered_urls:
        return "web_crawler"
    print("[Router] No relevant URLs after filtering — ending pipeline.")
    return "__end__"


def route_after_crawl(state: State) -> Literal["url_verifier", "__end__"]:
    if state.crawled_docs:
        return "url_verifier"
    print("[Router] No documents crawled — ending pipeline.")
    return "__end__"


def route_after_url_verify(state: State) -> Literal["source_passthrough", "__end__"]:
    if state.crawled_docs:
        return "source_passthrough"
    print("[Router] URL verifier dropped all documents — ending pipeline.")
    return "__end__"


def route_after_verify(state: State) -> Literal["mongo_logger", "__end__"]:
    if state.verified_sources:
        return "mongo_logger"
    print("[Router] All sources rejected — ending pipeline.")
    return "__end__"


async def log_and_preprocess(state: State, config=None):
    """Run mongo_logger then preprocessor sequentially.

    Both steps are optional; failures are logged and pipeline continues.
    """
    import uuid as _uuid

    try:
        log_result = await log_to_mongo(state, config)
    except Exception as exc:
        print(f"[Graph] mongo_logger failed: {exc}. Continuing with generated session_id.")
        log_result = {
            "raw_doc_ids": [src.url for src in state.verified_sources],
            "raw_vector_ids": [],
            "session_id": _uuid.uuid4().hex[:24],
        }

    try:
        class _StateView:
            """Lightweight proxy: overrides specific attrs, forwards the rest."""

            def __init__(self, inner, overrides):
                object.__setattr__(self, "_inner", inner)
                object.__setattr__(self, "_ovr", overrides)

            def __getattr__(self, name):
                ovr = object.__getattribute__(self, "_ovr")
                if name in ovr:
                    return ovr[name]
                return getattr(object.__getattribute__(self, "_inner"), name)

        overrides = {k: v for k, v in log_result.items() if hasattr(state, k)}
        updated = _StateView(state, overrides)
        pre_result = await preprocess(updated, config)
    except Exception as exc:
        print(f"[Graph] preprocessor failed: {exc}. ChromaDB skipped — pipeline continues.")
        pre_result = {}

    return {**log_result, **pre_result}


workflow = StateGraph(
    State,
    input=InputState,
    output=OutputState,
    config_schema=Configuration,
)

workflow.add_node("intent_parser", parse_intent)
workflow.add_node("url_discovery", discover_urls)
workflow.add_node("url_relevance_filter", filter_relevant_urls)
workflow.add_node("web_crawler", crawl_pages)
workflow.add_node("url_verifier", verify_urls)
workflow.add_node("source_passthrough", pass_through_sources)
workflow.add_node("mongo_logger", log_and_preprocess)
workflow.add_node("incode_structurer", build_structured_results)

workflow.add_edge("__start__", "intent_parser")
workflow.add_edge("intent_parser", "url_discovery")
workflow.add_conditional_edges("url_discovery", route_after_discovery)
workflow.add_conditional_edges("url_relevance_filter", route_after_relevance)
workflow.add_conditional_edges("web_crawler", route_after_crawl)
workflow.add_conditional_edges("url_verifier", route_after_url_verify)
workflow.add_conditional_edges("source_passthrough", route_after_verify)
workflow.add_edge("mongo_logger", "incode_structurer")
workflow.add_edge("incode_structurer", "__end__")

graph = workflow.compile()
graph.name = "CrawlerPipeline"
