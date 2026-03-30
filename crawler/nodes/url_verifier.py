"""URL Verifier node.

Applies notebook-inspired URL verification on crawled pages:
1) Metadata enrichment (title, meta description/keywords, canonical URL, language)
2) Blocked/challenge-page rejection
3) Metadata-aware thin-content handling
4) LLM relevance gating (metadata + content)
5) Duplicate clustering and canonical URL selection
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from html import unescape
from typing import Any, Optional
from urllib.parse import parse_qsl, urlparse
import difflib

import httpx
from langchain_core.runnables import RunnableConfig

from crawler.config import Configuration
from crawler.cost_tracker import tracker
from crawler.llm import replicate
from crawler.models import CrawledDoc
from crawler.state import State


_BLOCKED_MARKERS = (
    "access denied",
    "just a moment",
    "attention required",
    "captcha",
    "forbidden",
    "blocked",
    "temporarily unavailable",
    "page not found",
    "404",
    "verify you are human",
    "cloudflare",
)

_TITLE_RE = re.compile(r"<title[^>]*>(.*?)</title>", re.IGNORECASE | re.DOTALL)
_HTML_LANG_RE = re.compile(r"<html[^>]*\blang=[\"']?([^\"'\s>]+)", re.IGNORECASE)
_META_RE = re.compile(
    r"<meta[^>]+(?:name|property)=[\"']([^\"']+)[\"'][^>]*content=[\"']([^\"']*)[\"'][^>]*>",
    re.IGNORECASE,
)
_CANONICAL_RE = re.compile(
    r"<link[^>]+rel=[\"'][^\"']*canonical[^\"']*[\"'][^>]*href=[\"']([^\"']+)[\"'][^>]*>",
    re.IGNORECASE,
)

_RELEVANCE_PROMPT = """\
You are a relevance classifier for arbitrary user queries.

User query: {query}
Target region (optional): {region}

Use both scraped metadata and content.
Respond ONLY with valid JSON and this exact structure:
{{
  "score": <float 0.0-1.0>,
  "reasoning": "<one sentence>",
  "keywords": ["kw1", "kw2", "kw3"],
  "query_fit": <true or false>,
  "region_match": <true or false>,
  "category": "<short free-text label>"
}}

Scraped metadata:
{metadata}

Content (first 2000 chars):
{content}
"""


@dataclass
class _RelevanceResult:
    score: float
    reasoning: str
    keywords: list[str]
    query_fit: bool
    region_match: bool
    category: str


def _normalize_space(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def _strip_html(text: str) -> str:
    text = re.sub(r"<script\b[^>]*>.*?</script>", " ", text, flags=re.IGNORECASE | re.DOTALL)
    text = re.sub(r"<style\b[^>]*>.*?</style>", " ", text, flags=re.IGNORECASE | re.DOTALL)
    text = re.sub(r"<[^>]+>", " ", text)
    return _normalize_space(unescape(text))


def _extract_metadata(html: str, base_url: str) -> dict[str, Any]:
    title = ""
    m = _TITLE_RE.search(html)
    if m:
        title = _normalize_space(_strip_html(m.group(1)))

    lang = ""
    m = _HTML_LANG_RE.search(html)
    if m:
        lang = _normalize_space(m.group(1)).lower()

    canonical_url = ""
    m = _CANONICAL_RE.search(html)
    if m:
        canonical_url = _normalize_space(unescape(m.group(1)))

    meta: dict[str, str] = {}
    for key, val in _META_RE.findall(html):
        lk = key.strip().lower()
        if lk and lk not in meta:
            meta[lk] = _normalize_space(unescape(val))

    desc = meta.get("description") or meta.get("og:description") or meta.get("twitter:description") or ""
    site_name = meta.get("og:site_name") or meta.get("twitter:site") or ""
    keywords_raw = meta.get("keywords", "")
    meta_keywords = [k.strip() for k in keywords_raw.split(",") if k.strip()][:12]

    return {
        "title": title,
        "description": desc,
        "keywords": meta_keywords,
        "site_name": site_name,
        "canonical_url": canonical_url,
        "lang": lang,
        "metadata_word_count": len(_normalize_space(" ".join([title, desc, " ".join(meta_keywords), site_name])).split()),
    }


def _is_blocked(title: str, meta_description: str) -> bool:
    check = f"{title} {meta_description}".lower()
    return any(marker in check for marker in _BLOCKED_MARKERS)


def _normalize_url(url: str) -> str:
    try:
        parsed = urlparse((url or "").strip())
        host = (parsed.netloc or "").lower()
        if host.startswith("www."):
            host = host[4:]

        path = (parsed.path or "/").rstrip("/").lower()
        path = re.sub(r"/+", "/", path)

        drop_keys = {"ref", "source", "fbclid", "gclid"}
        kept: list[tuple[str, str]] = []
        for k, v in parse_qsl(parsed.query, keep_blank_values=False):
            lk = k.lower()
            if lk.startswith("utm_") or lk in drop_keys:
                continue
            kept.append((k, v))
        kept.sort()
        q = "&".join(f"{k}={v}" for k, v in kept)
        return f"{host}{path}" + (f"?{q}" if q else "")
    except Exception:
        return (url or "").strip().lower().rstrip("/")


def _url_host_path(url: str) -> tuple[str, str]:
    parsed = urlparse(url or "")
    host = (parsed.netloc or "").lower()
    if host.startswith("www."):
        host = host[4:]
    path = (parsed.path or "/").lower()
    path = re.sub(r"/+", "/", path).rstrip("/")
    return host, path


def _token_set(doc: CrawledDoc) -> set[str]:
    text = " ".join(
        [
            doc.page_title,
            doc.meta_description,
            " ".join(doc.relevance_keywords),
            " ".join(doc.meta_keywords),
            doc.site_name,
            doc.category,
        ]
    ).lower()
    tokens = re.findall(r"[a-z0-9][a-z0-9-]+", text)
    stop = {
        "the", "and", "for", "with", "this", "that", "from", "are", "was", "www", "http", "https",
        "official", "home", "page", "com", "org", "net", "blog", "news", "latest",
    }
    return {t for t in tokens if len(t) > 2 and t not in stop}


def _pair_features(i: int, j: int, docs: list[CrawledDoc], token_sets: list[set[str]]) -> dict[str, Any]:
    overlap = len(token_sets[i] & token_sets[j])
    same_category = docs[i].category == docs[j].category and docs[i].category != "other"

    host_i, path_i = _url_host_path(docs[i].canonical_url or docs[i].url)
    host_j, path_j = _url_host_path(docs[j].canonical_url or docs[j].url)
    same_host = bool(host_i and host_j and host_i == host_j)
    path_sim = difflib.SequenceMatcher(None, path_i, path_j).ratio() if (path_i and path_j) else 0.0

    mk_i = {k.lower().strip() for k in docs[i].meta_keywords if k.strip()}
    mk_j = {k.lower().strip() for k in docs[j].meta_keywords if k.strip()}
    meta_overlap = len(mk_i & mk_j)

    title_i = (docs[i].page_title or docs[i].url).lower()
    title_j = (docs[j].page_title or docs[j].url).lower()
    title_sim = difflib.SequenceMatcher(None, title_i, title_j).ratio()

    return {
        "overlap": overlap,
        "same_category": same_category,
        "same_host": same_host,
        "path_sim": path_sim,
        "meta_overlap": meta_overlap,
        "title_sim": title_sim,
    }


def _is_true_duplicate(feats: dict[str, Any]) -> bool:
    if feats["same_host"] and feats["path_sim"] >= 0.96:
        return True
    if feats["same_host"] and (feats["overlap"] >= 4 or feats["meta_overlap"] >= 3):
        return True
    if feats["title_sim"] >= 0.92 and feats["overlap"] >= 3:
        return True
    if feats["path_sim"] >= 0.88 and feats["meta_overlap"] >= 2 and feats["overlap"] >= 2:
        return True
    return False


class _URLRelevanceAgent:
    def __init__(self, *, model: str, threshold: float, user_query: str, user_region: str) -> None:
        self.model = model
        self.threshold = threshold
        self.user_query = user_query
        self.user_region = user_region

    def _parse_json(self, raw: str) -> Optional[dict[str, Any]]:
        cleaned = raw.strip()
        if cleaned.startswith("```"):
            cleaned = cleaned.split("\n", 1)[1].rsplit("```", 1)[0]
        m = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if not m:
            return None
        try:
            return json.loads(m.group())
        except json.JSONDecodeError:
            return None

    def classify(self, doc: CrawledDoc) -> _RelevanceResult:
        metadata_payload = {
            "url": doc.url,
            "page_title": doc.page_title,
            "meta_description": doc.meta_description,
            "meta_keywords": doc.meta_keywords[:12],
            "site_name": doc.site_name,
            "canonical_url": doc.canonical_url,
            "crawl_method": doc.crawl_method,
        }
        prompt = _RELEVANCE_PROMPT.format(
            query=self.user_query,
            region=self.user_region or "<none>",
            metadata=json.dumps(metadata_payload, ensure_ascii=True),
            content=(doc.content or "")[:2000],
        )

        t0 = time.time()
        try:
            output = replicate.run(
                self.model,
                input={
                    "prompt": prompt,
                    "max_tokens": 350,
                    "temperature": 0.1,
                    "system_prompt": "Respond only with valid JSON, no markdown, no explanation.",
                },
            )
            raw = "".join(str(chunk) for chunk in output)
            tracker.record(
                node="url_verifier_relevance",
                model=self.model,
                input_tokens=len(prompt) // 4,
                output_tokens=len(raw) // 4,
                latency_s=time.time() - t0,
            )
            parsed = self._parse_json(raw) or {}
        except Exception as exc:
            print(f"[URLVerifier] relevance LLM failed for {doc.url}: {exc}")
            parsed = {}

        score = float(parsed.get("score", 0.0) or 0.0)
        reasoning = str(parsed.get("reasoning", "parse_failed"))
        keywords = parsed.get("keywords") if isinstance(parsed.get("keywords"), list) else []
        query_fit = bool(parsed.get("query_fit", False))
        region_match = bool(parsed.get("region_match", True)) if self.user_region else True
        category = str(parsed.get("category", "other")).strip().lower() or "other"
        category = re.sub(r"[^a-z0-9 _\-/+]+", " ", category)
        category = re.sub(r"\s+", " ", category).strip(" _-/+")[:40] or "other"

        return _RelevanceResult(
            score=max(0.0, min(1.0, score)),
            reasoning=reasoning,
            keywords=[str(k).strip() for k in keywords[:12] if str(k).strip()],
            query_fit=query_fit,
            region_match=region_match,
            category=category,
        )


async def _fetch_metadata(url: str) -> dict[str, Any]:
    try:
        async with httpx.AsyncClient(follow_redirects=True, timeout=10.0) as client:
            resp = await client.get(url)
            ctype = resp.headers.get("content-type", "").lower()
            if "text/html" not in ctype and "application/xhtml+xml" not in ctype:
                return {}
            return _extract_metadata(resp.text, str(resp.url or url))
    except Exception:
        return {}


async def verify_urls(
    state: State, config: Optional[RunnableConfig] = None
) -> dict[str, Any]:
    configuration = Configuration.from_runnable_config(config)

    total_input = len(state.crawled_docs)
    if total_input == 0:
        return {"crawled_docs": [], "url_verifier_stats": {"total_input": 0}}

    relevance = _URLRelevanceAgent(
        model=configuration.model,
        threshold=configuration.min_verifier_relevance_score,
        user_query=state.user_query,
        user_region=configuration.verifier_user_region,
    )

    prepared: list[CrawledDoc] = []
    blocked_skipped = 0
    thin_skipped = 0
    metadata_enriched = 0

    for doc in state.crawled_docs:
        meta = await _fetch_metadata(doc.url)

        doc.page_title = meta.get("title", "") or doc.page_title
        doc.meta_description = meta.get("description", "") or doc.meta_description
        doc.meta_keywords = list(meta.get("keywords", [])) or doc.meta_keywords
        doc.site_name = meta.get("site_name", "") or doc.site_name
        doc.canonical_url = meta.get("canonical_url", "") or doc.canonical_url
        doc.language = meta.get("lang", "") or doc.language

        meta_text = " ".join([doc.page_title, doc.meta_description, " ".join(doc.meta_keywords), doc.site_name]).strip()
        meta_wc = len(meta_text.split())

        if _is_blocked(doc.page_title, doc.meta_description) and doc.word_count < 120:
            blocked_skipped += 1
            print(f"[URLVerifier] DROP blocked page {doc.url[:90]}")
            continue

        if doc.word_count < configuration.min_word_count and meta_wc >= 8:
            doc.content = (doc.content.strip() + "\n\n[METADATA]\n" + meta_text).strip()
            doc.word_count = len(doc.content.split())
            metadata_enriched += 1

        if doc.word_count < configuration.min_word_count and meta_wc < 8:
            thin_skipped += 1
            print(
                f"[URLVerifier] DROP thin page {doc.url[:90]} "
                f"(word_count={doc.word_count}, meta_words={meta_wc})"
            )
            continue

        rel = relevance.classify(doc)
        doc.relevance_score = round(rel.score, 3)
        doc.relevance_reasoning = rel.reasoning
        doc.relevance_keywords = rel.keywords or doc.meta_keywords[:3]
        doc.query_fit = rel.query_fit
        doc.region_match = rel.region_match
        doc.category = rel.category

        if rel.score >= configuration.min_verifier_relevance_score and rel.query_fit and rel.region_match:
            prepared.append(doc)
            print(f"[URLVerifier] PASS {doc.url[:80]} score={doc.relevance_score:.2f} cat={doc.category}")
        else:
            print(
                f"[URLVerifier] DROP {doc.url[:80]} score={doc.relevance_score:.2f} "
                f"query_fit={doc.query_fit} region_match={doc.region_match}"
            )

    if not prepared:
        stats = {
            "total_input": total_input,
            "metadata_enriched": metadata_enriched,
            "blocked_skipped": blocked_skipped,
            "thin_skipped": thin_skipped,
            "relevant_count": 0,
            "duplicate_count": 0,
            "canonical_count": 0,
        }
        return {"crawled_docs": [], "url_verifier_stats": stats}

    token_sets = [_token_set(doc) for doc in prepared]
    labels = [-1] * len(prepared)
    cluster_map: dict[int, list[int]] = {}
    next_cluster = 0

    # Stage 1: exact canonical/normalised URL duplicates
    by_norm: dict[str, list[int]] = {}
    for i, doc in enumerate(prepared):
        key = _normalize_url(doc.canonical_url or doc.url)
        by_norm.setdefault(key, []).append(i)

    for idxs in by_norm.values():
        if len(idxs) < 2:
            continue
        cid = next_cluster
        next_cluster += 1
        cluster_map[cid] = idxs[:]
        for idx in idxs:
            labels[idx] = cid

    # Stage 2: pairwise duplicate checks
    for i in range(len(prepared)):
        if labels[i] != -1:
            continue
        labels[i] = next_cluster
        cluster_map[next_cluster] = [i]
        for j in range(i + 1, len(prepared)):
            feats = _pair_features(i, j, prepared, token_sets)
            if _is_true_duplicate(feats):
                labels[j] = labels[i]
                cluster_map[labels[i]].append(j)
        next_cluster += 1

    canonical_docs: list[CrawledDoc] = []
    duplicate_count = 0

    for cid, idxs in cluster_map.items():
        for idx in idxs:
            prepared[idx].cluster_id = cid

        canonical_idx = max(
            idxs,
            key=lambda i: (prepared[i].word_count, prepared[i].relevance_score),
        )
        canonical_docs.append(prepared[canonical_idx])

        for idx in idxs:
            if idx == canonical_idx:
                prepared[idx].is_duplicate = False
                continue
            prepared[idx].is_duplicate = True
            duplicate_count += 1
            print(
                f"[URLVerifier] DUPE {prepared[idx].url[:70]} -> "
                f"{prepared[canonical_idx].url[:70]}"
            )

    stats = {
        "total_input": total_input,
        "metadata_enriched": metadata_enriched,
        "blocked_skipped": blocked_skipped,
        "thin_skipped": thin_skipped,
        "relevant_count": len(prepared),
        "duplicate_count": duplicate_count,
        "canonical_count": len(canonical_docs),
    }

    print(
        f"[URLVerifier] kept {len(canonical_docs)}/{total_input} pages "
        f"(relevant={len(prepared)}, dupes={duplicate_count}, blocked={blocked_skipped}, thin={thin_skipped})"
    )

    return {
        "crawled_docs": canonical_docs,
        "url_verifier_stats": stats,
    }
