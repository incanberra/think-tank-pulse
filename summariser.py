"""OpenRouter AI economic-security analyst & cross-think-tank consolidation engine.

Transforms unseen think-tank publications (articles, policy briefs, PDFs) into
a structured, decision-focused intelligence briefing in Australian English across
five economic-security pillars mapped from the 14 canonical topics:
    - trade_coercion       (Economic Coercion, Export Controls & Sanctions, Reshoring)
    - critical_minerals    (Critical Minerals, Other Critical Dependencies)
    - emerging_tech        (Emerging Technologies, IP Theft, Economic Espionage)
    - energy_infra         (Energy & Transition, Food & Water, Critical Infrastructure)
    - geoeconomics_finance (FDI Screening, Currency Weaponisation, Sovereign Debt)

Model Policy:
    - Defaults to `z-ai/glm-5.3-flash` via OpenRouter with verified
      `fireworks,together` provider routing and low reasoning effort.
    - Strictly enforces the owner's no-Haiku restriction: any Anthropic Haiku
      model identifier is rejected immediately before any API request is made.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import json
import logging
import os
import random
import re
import threading
import time
from typing import Any, Callable

import requests

from config import (
    CANONICAL_TOPICS,
    OPENROUTER_API_KEY as CONFIG_OPENROUTER_API_KEY,
    OPENROUTER_MODEL as CONFIG_OPENROUTER_MODEL,
    PILLAR_META,
    REVIEW_PROVIDER_ORDER,
    REVIEW_REASONING_EFFORT,
    TOPIC_SHORT_LABELS,
    TOPIC_TO_PILLAR,
    assertModelAllowed,
    loadWatchlist,
    matchWatchlistAlerts,
)
from tt_discovery.selection_policy import BOUNDARY as READER_SCOPE_BOUNDARY

logger = logging.getLogger(__name__)

OPENROUTER_CHAT_URL = "https://openrouter.ai/api/v1/chat/completions"

# Batch sizing balances prompt recall across long policy briefs against latency.
MAX_BATCH_SIZE: int = 10
MAX_ARTICLE_CHARS: int = 4500
MAX_CONCURRENT_BATCHES: int = 3

VALID_PILLARS: tuple[str, ...] = tuple(PILLAR_META.keys())
VALID_IMPACTS: tuple[str, ...] = ("High", "Medium", "Low")

_PROVIDER_SLUGS: dict[str, str] = {
    "Z.AI": "z-ai",
    "Together": "together",
    "Fireworks": "fireworks",
}
_quarantineLock = threading.Lock()


def _resolveApiKey(apiKey: str | None = None) -> str:
    key = (apiKey or os.getenv("OPENROUTER_API_KEY") or CONFIG_OPENROUTER_API_KEY or "").strip()
    if not key:
        raise RuntimeError(
            "OPENROUTER_API_KEY is not configured. Set OPENROUTER_API_KEY in your environment or .env file."
        )
    return key


def _resolveModel(model: str | None = None) -> str:
    chosen = (model or os.getenv("OPENROUTER_MODEL") or CONFIG_OPENROUTER_MODEL or "z-ai/glm-5.3-flash").strip()
    return assertModelAllowed(chosen)


def _extractJsonPayload(rawText: str) -> Any:
    """Parse JSON from a model response, tolerating optional markdown code fences."""
    cleaned = (rawText or "").strip()
    if not cleaned:
        raise ValueError("Empty model response")
    fenceMatch = re.search(r"```(?:json)?\s*(.*?)\s*```", cleaned, flags=re.DOTALL)
    candidate = fenceMatch.group(1).strip() if fenceMatch else cleaned
    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        # Fallback: locate outermost JSON object if the model added brief prose.
        startIdx = candidate.find("{")
        endIdx = candidate.rfind("}")
        if startIdx != -1 and endIdx > startIdx:
            return json.loads(candidate[startIdx : endIdx + 1])
        raise


def callOpenRouterJson(
    messages: list[dict[str, str]],
    *,
    model: str | None = None,
    apiKey: str | None = None,
    maxTokens: int = 6000,
    maxRetries: int = 4,
    initialDelay: float = 2.5,
    quarantinedProviders: set[str] | None = None,
) -> dict[str, Any]:
    """Send a bounded JSON chat-completion request to OpenRouter with retries."""
    resolvedModel = _resolveModel(model)
    resolvedKey = _resolveApiKey(apiKey)

    payload: dict[str, Any] = {
        "model": resolvedModel,
        "messages": messages,
        "temperature": 0.1,
        "max_tokens": maxTokens,
        "response_format": {"type": "json_object"},
        "provider": {"require_parameters": True},
    }

    defaultOrder = "fireworks,together" if resolvedModel == "z-ai/glm-5.3-flash" else ""
    orderEnv = os.getenv("REVIEW_PROVIDER_ORDER", REVIEW_PROVIDER_ORDER or defaultOrder)
    orderList = [p.strip() for p in orderEnv.split(",") if p.strip()]
    if orderList:
        payload["provider"]["order"] = orderList

    effortDefault = "low" if resolvedModel == "z-ai/glm-5.3-flash" else ""
    effort = os.getenv("REVIEW_REASONING_EFFORT", REVIEW_REASONING_EFFORT or effortDefault).strip().lower()
    if effort in {"none", "minimal", "low", "medium", "high"}:
        payload["reasoning"] = {"effort": effort}

    headers = {
        "Authorization": f"Bearer {resolvedKey}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://github.com/incanberra/think-tank-pulse",
        "X-Title": "Think Tank Economic Security Pulse",
    }

    localQuarantine = quarantinedProviders if quarantinedProviders is not None else set()
    delay = initialDelay

    for attempt in range(maxRetries):
        with _quarantineLock:
            if localQuarantine:
                payload["provider"]["ignore"] = sorted(localQuarantine)
            else:
                payload["provider"].pop("ignore", None)

        transient = False
        providerName: str | None = None
        try:
            resp = requests.post(
                OPENROUTER_CHAT_URL,
                headers=headers,
                json=payload,
                timeout=(10, 120),
            )
            if resp.status_code != 200:
                transient = resp.status_code in {408, 429, 500, 502, 503, 504}
                detail = resp.text[:240]
                try:
                    errJson = resp.json()
                    meta = (errJson.get("error") or {}).get("metadata") or {}
                    providerName = meta.get("provider_name")
                    errMsg = (errJson.get("error") or {}).get("message")
                    if errMsg:
                        detail = str(errMsg)[:240]
                except ValueError:
                    pass
                raise RuntimeError(f"OpenRouter HTTP {resp.status_code}: {detail}")

            body = resp.json()
            providerName = body.get("provider")
            choices = body.get("choices") or []
            if not choices:
                raise ValueError("OpenRouter returned no choices")
            choice = choices[0]
            finishReason = choice.get("finish_reason")
            if finishReason in {"content_filter", "error"}:
                raise ValueError(f"Incomplete OpenRouter response: {finishReason}")

            content = (choice.get("message") or {}).get("content") or ""
            parsed = _extractJsonPayload(content)
            if not isinstance(parsed, dict):
                raise ValueError("Expected top-level JSON object from OpenRouter")
            return parsed

        except (requests.RequestException, ValueError, RuntimeError) as exc:
            transient = transient or isinstance(
                exc, (requests.Timeout, requests.ConnectionError, ValueError)
            )
            if providerName and providerName in _PROVIDER_SLUGS:
                with _quarantineLock:
                    localQuarantine.add(_PROVIDER_SLUGS[providerName])
            if not transient or attempt + 1 >= maxRetries:
                raise
            sleepFor = min(delay, 25.0) + random.uniform(0.2, 1.0)
            logger.warning(
                "OpenRouter transient error (attempt %d/%d): %s — retrying in %.1fs",
                attempt + 1,
                maxRetries,
                str(exc)[:140],
                sleepFor,
            )
            time.sleep(sleepFor)
            delay *= 2

    raise RuntimeError("OpenRouter request exhausted retries")


def _normaliseTopicLabel(rawTopic: str) -> str | None:
    """Map a model-returned topic string to its clean display label."""
    cleaned = str(rawTopic or "").strip()
    if not cleaned:
        return None
    if cleaned in TOPIC_SHORT_LABELS:
        return TOPIC_SHORT_LABELS[cleaned]
    lowered = cleaned.lower()
    for fullName, shortName in TOPIC_SHORT_LABELS.items():
        if lowered == fullName.lower() or lowered == shortName.lower():
            return shortName
    # Preserve concise custom sub-theme tags if sensible.
    return cleaned[:42] if len(cleaned) <= 42 else None


def _resolvePillar(rawPillar: str | None, rawTopics: list[str]) -> str:
    """Resolve a valid pillar key, falling back to canonical topic mapping."""
    cleaned = str(rawPillar or "").strip().lower()
    if cleaned in VALID_PILLARS:
        return cleaned

    for topic in rawTopics:
        if topic in TOPIC_TO_PILLAR:
            return TOPIC_TO_PILLAR[topic]
        tLower = str(topic).lower()
        for fullName, pillarKey in TOPIC_TO_PILLAR.items():
            if tLower == fullName.lower() or tLower == TOPIC_SHORT_LABELS.get(fullName, "").lower():
                return pillarKey

    # Keyword heuristic fallback.
    joined = " ".join(str(t).lower() for t in rawTopics)
    if any(k in joined for k in ("mineral", "rare earth", "supply", "dependenc")):
        return "critical_minerals"
    if any(k in joined for k in ("tech", "chip", "semiconductor", "ai", "espionage", "ip")):
        return "emerging_tech"
    if any(k in joined for k in ("energy", "food", "water", "infra", "cable", "grid")):
        return "energy_infra"
    if any(k in joined for k in ("fdi", "investment", "currency", "debt", "finance")):
        return "geoeconomics_finance"
    return "trade_coercion"


def _normaliseImpact(rawImpact: Any) -> str:
    val = str(rawImpact or "").strip().title()
    if val in VALID_IMPACTS:
        return val
    if val in {"5", "4", "Main", "Main Brief", "Critical"}:
        return "High"
    if val in {"3", "Further Reading", "Supporting"}:
        return "Medium"
    return "Medium"


def _buildBatchSystemPrompt() -> str:
    topicsBullet = "\n".join(f"- {t} -> pillar `{TOPIC_TO_PILLAR[t]}`" for t in CANONICAL_TOPICS)
    return f"""You are a senior Australian economic-security intelligence analyst briefing busy policymakers.
Write exclusively in crisp, direct Australian English (e.g., analyse, organisation, weaponisation, defence, programme).

{READER_SCOPE_BOUNDARY}

CANONICAL TOPICS AND PILLAR MAPPING:
{topicsBullet}

TASK:
Review the numbered think-tank publications below.
1. EXCLUDE any publication that fails the economic-security READER SCOPE gate (e.g., general domestic politics, routine military/operational updates, niche AI ethics/applications without a substantive strategic economic mechanism, or thin teasers with no clear economic-security content). Do NOT include excluded items in the output array.
2. MERGE multiple publications in the same batch ONLY if they directly analyse the exact same specific policy action, summit announcement, or event. Otherwise keep distinct research papers separate.
3. For each qualifying publication (or merged event), output an object with:
   - `headline`: Crisp, factual analytical headline (max 14 words, no clickbait).
   - `pillar`: One of `trade_coercion`, `critical_minerals`, `emerging_tech`, `energy_infra`, `geoeconomics_finance`.
   - `topics`: Array of 1–3 matching canonical topic names from the list above.
   - `impact`: `"High"` for Main Brief (central, high-value economic-security analysis), `"Medium"` for Further Reading (sustained supporting analysis), or `"Low"` for niche supporting work.
   - `summary`: 2–3 tight, concrete sentences capturing the core economic mechanism, key countries/sectors, and analytical finding. Never fabricate figures or claims not in the text.
   - `whyItMatters`: 1 direct sentence on strategic or policy implications (noting relevance to Australia or the Indo-Pacific where substantiated).
   - `entities`: Array of 2–5 key countries, institutions, companies, or agreements named in the piece.
   - `sourceIndices`: Array of 1-based integer article IDs from the input batch that support this story.

Return STRICT JSON with this exact top-level shape:
{{
  "stories": [ ... ],
  "excludedCount": 0
}}"""


def _buildBatchUserPrompt(batch: list[dict[str, Any]], startIndex: int) -> str:
    lines: list[str] = []
    for offset, article in enumerate(batch):
        idx = startIndex + offset
        body = (article.get("fullText") or article.get("rawSummary") or "").strip()
        if len(body) > MAX_ARTICLE_CHARS:
            body = body[:MAX_ARTICLE_CHARS].rstrip() + " [truncated]"
        lines.append(
            f"--- ARTICLE #{idx} ---\n"
            f"Institution: {article.get('sourceName', 'Unknown')}\n"
            f"Title: {article.get('title', '')}\n"
            f"Published: {article.get('publishedAt') or 'Unknown'}\n"
            f"Type: {article.get('itemType') or 'article'}\n"
            f"URL: {article.get('url', '')}\n"
            f"Text:\n{body or '(No body text available)'}\n"
        )
    return "\n".join(lines)


def _attachSourcesAndAlerts(
    rawStories: list[dict[str, Any]],
    articlesByIdx: dict[int, dict[str, Any]],
    watchlist: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Normalise model stories, attach verified source links, and match watchlist alerts."""
    normalised: list[dict[str, Any]] = []
    for item in rawStories:
        if not isinstance(item, dict):
            continue
        headline = str(item.get("headline") or "").strip()
        summary = str(item.get("summary") or "").strip()
        if not headline or not summary:
            continue

        indices = item.get("sourceIndices") or []
        if not isinstance(indices, list):
            indices = [indices]

        sourcesList: list[dict[str, str]] = []
        seenUrls: set[str] = set()
        latestPublished: str | None = None
        rawTextFragments: list[str] = [headline, summary, str(item.get("whyItMatters") or "")]

        for rawIdx in indices:
            try:
                art = articlesByIdx.get(int(rawIdx))
            except (TypeError, ValueError):
                art = None
            if not art:
                continue
            url = str(art.get("url") or "").strip()
            if not url or url in seenUrls:
                continue
            seenUrls.add(url)
            sourcesList.append({
                "sourceName": str(art.get("sourceName") or "Think Tank"),
                "name": str(art.get("sourceName") or "Think Tank"),
                "url": url,
                "title": str(art.get("title") or headline),
                "publishedAt": str(art.get("publishedAt") or ""),
            })
            rawTextFragments.append(str(art.get("title") or ""))
            rawTextFragments.append(str(art.get("rawSummary") or ""))
            pub = art.get("publishedAt")
            if pub and (latestPublished is None or str(pub) > latestPublished):
                latestPublished = str(pub)

        if not sourcesList:
            continue

        rawTopics = item.get("topics") or item.get("commodities") or []
        if isinstance(rawTopics, str):
            rawTopics = [rawTopics]
        cleanTopics: list[str] = []
        for t in rawTopics:
            label = _normaliseTopicLabel(t)
            if label and label not in cleanTopics:
                cleanTopics.append(label)

        pillar = _resolvePillar(item.get("pillar"), list(rawTopics) + cleanTopics)
        impact = _normaliseImpact(item.get("impact"))
        entities = [
            str(e).strip()
            for e in (item.get("entities") or [])
            if str(e).strip()
        ][:6]
        rawTextFragments.extend(entities)
        rawTextFragments.extend(cleanTopics)

        alertMatches = matchWatchlistAlerts(rawTextFragments, watchlist=watchlist)

        normalised.append({
            "headline": headline,
            "pillar": pillar,
            "impact": impact,
            "impactLevel": impact,
            "summary": summary,
            "whyItMatters": str(item.get("whyItMatters") or "").strip(),
            # Store topics in `commodities` as well so storage.py & templates stay 100% compatible.
            "commodities": cleanTopics,
            "topics": cleanTopics,
            "entities": entities,
            "sources": sourcesList,
            "publishedAt": latestPublished or datetime.now(timezone.utc).isoformat(),
            "alertMatches": alertMatches,
        })

    return normalised


def _buildFallbackExecutiveSummary(stories: list[dict[str, Any]]) -> dict[str, str]:
    """Deterministic executive summary fallback if Stage-2 synthesis fails."""
    counts = {k: 0 for k in VALID_PILLARS}
    for s in stories:
        p = s.get("pillar")
        if p in counts:
            counts[p] += 1

    if not stories:
        summary: dict[str, str] = {
            "leadTakeaway": "No new qualifying economic-security publications were identified in this scan window.",
        }
        for key, meta in PILLAR_META.items():
            summary[key] = f"No new {meta['label'].lower()} publications in this edition."
        return summary

    highCount = sum(1 for s in stories if s.get("impact") == "High")
    summary = {
        "leadTakeaway": (
            f"This edition synthesises {len(stories)} qualifying economic-security "
            f"{'publication' if len(stories) == 1 else 'publications'} "
            f"({highCount} Main Brief / High Impact) across monitored global think tanks."
        )
    }
    for key, meta in PILLAR_META.items():
        pillarStories = [s for s in stories if s.get("pillar") == key]
        if pillarStories:
            lead = pillarStories[0]["headline"]
            summary[key] = f"{len(pillarStories)} {'update' if len(pillarStories) == 1 else 'updates'}, led by: {lead}."
        else:
            summary[key] = f"No new {meta['label'].lower()} developments in this edition."
    return summary


def _consolidateAndSynthesise(
    stories: list[dict[str, Any]],
    *,
    model: str | None = None,
    apiKey: str | None = None,
    quarantinedProviders: set[str] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Stage-2 pass: deduplicate cross-batch stories and generate Executive Summary."""
    if not stories:
        return [], _buildFallbackExecutiveSummary([])

    compactStories = [
        {
            "id": idx,
            "headline": s["headline"],
            "pillar": s["pillar"],
            "impact": s["impact"],
            "topics": s.get("topics", []),
            "institutions": [src["name"] for src in s.get("sources", [])],
            "summary": s["summary"],
        }
        for idx, s in enumerate(stories, 1)
    ]

    pillarKeysStr = ", ".join(VALID_PILLARS)
    systemPrompt = (
        "You are an editor-in-chief compiling an Australian English executive briefing on "
        "economic security from global think tanks.\n"
        "Given the candidate stories below:\n"
        "1. Identify any cross-batch duplicate groups that cover the EXACT same specific policy event "
        "(return `mergeGroups` as an array of integer ID arrays, e.g. `[[2, 7]]`, or `[]` if none).\n"
        "2. Write a crisp `executiveSummary` JSON object with:\n"
        "   - `leadTakeaway`: 2 sentences capturing the single most consequential economic-security trend in this edition.\n"
        f"   - One 1–2 sentence synthesis for each pillar key: {pillarKeysStr} "
        "(state plainly if a pillar has no new developments).\n"
        "Return STRICT JSON: {\"mergeGroups\": [...], \"executiveSummary\": {...}}."
    )

    try:
        result = callOpenRouterJson(
            [
                {"role": "system", "content": systemPrompt},
                {"role": "user", "content": json.dumps(compactStories, ensure_ascii=False)},
            ],
            model=model,
            apiKey=apiKey,
            maxTokens=2200,
            quarantinedProviders=quarantinedProviders,
        )
    except Exception as exc:
        logger.warning("Stage-2 executive synthesis failed (%s); using deterministic fallback.", exc)
        return stories, _buildFallbackExecutiveSummary(stories)

    # Apply cross-batch merges if proposed.
    mergedStories = list(stories)
    rawGroups = result.get("mergeGroups") or []
    consumed: set[int] = set()
    if isinstance(rawGroups, list):
        rebuilt: list[dict[str, Any]] = []
        idToStory = {idx: s for idx, s in enumerate(stories, 1)}
        for group in rawGroups:
            if not isinstance(group, list) or len(group) < 2:
                continue
            validIds = [int(i) for i in group if isinstance(i, int) and i in idToStory and i not in consumed]
            if len(validIds) < 2:
                continue
            primary = dict(idToStory[validIds[0]])
            combinedSources = list(primary.get("sources", []))
            seenUrls = {src["url"] for src in combinedSources}
            combinedTopics = list(primary.get("topics", []))
            combinedEntities = list(primary.get("entities", []))
            combinedAlerts = list(primary.get("alertMatches", []))
            for otherId in validIds[1:]:
                other = idToStory[otherId]
                for src in other.get("sources", []):
                    if src["url"] not in seenUrls:
                        seenUrls.add(src["url"])
                        combinedSources.append(src)
                for t in other.get("topics", []):
                    if t not in combinedTopics:
                        combinedTopics.append(t)
                for e in other.get("entities", []):
                    if e not in combinedEntities:
                        combinedEntities.append(e)
                for a in other.get("alertMatches", []):
                    if a not in combinedAlerts:
                        combinedAlerts.append(a)
                if other.get("impact") == "High" or other.get("impactLevel") == "High":
                    primary["impact"] = "High"
                    primary["impactLevel"] = "High"
            primary["sources"] = combinedSources
            primary["topics"] = combinedTopics[:4]
            primary["commodities"] = primary["topics"]
            primary["entities"] = combinedEntities[:6]
            primary["alertMatches"] = combinedAlerts
            rebuilt.append(primary)
            consumed.update(validIds)

        for idx, s in enumerate(stories, 1):
            if idx not in consumed:
                rebuilt.append(s)
        mergedStories = rebuilt

    # Sort High Impact (Main Brief) first, then Medium, then Low.
    impactRank = {"High": 0, "Medium": 1, "Low": 2}
    mergedStories.sort(
        key=lambda s: (impactRank.get(s.get("impact", "Medium"), 1), -(len(s.get("alertMatches") or [])))
    )

    fallbackExec = _buildFallbackExecutiveSummary(mergedStories)
    rawExec = result.get("executiveSummary") if isinstance(result.get("executiveSummary"), dict) else {}
    execSummary: dict[str, str] = {
        "leadTakeaway": str(rawExec.get("leadTakeaway") or fallbackExec["leadTakeaway"]).strip()
    }
    for key in VALID_PILLARS:
        execSummary[key] = str(rawExec.get(key) or fallbackExec[key]).strip()

    return mergedStories, execSummary


def summariseUnseenArticles(
    articles: list[dict[str, Any]],
    *,
    model: str | None = None,
    apiKey: str | None = None,
    recentStories: list[dict[str, Any]] | None = None,
    progressCallback: Callable[[str, str], None] | None = None,
) -> dict[str, Any]:
    """Analyse unseen think-tank publications via OpenRouter into a structured briefing."""
    resolvedModel = _resolveModel(model)
    if not articles:
        return {
            "executiveSummary": _buildFallbackExecutiveSummary([]),
            "stories": [],
            "irrelevantUrls": [],
            "modelUsed": resolvedModel,
        }

    watchlist = loadWatchlist()
    batches: list[tuple[int, list[dict[str, Any]]]] = []
    for start in range(0, len(articles), MAX_BATCH_SIZE):
        batches.append((start + 1, articles[start : start + MAX_BATCH_SIZE]))

    articlesByIdx = {idx: art for idx, art in enumerate(articles, 1)}
    systemPrompt = _buildBatchSystemPrompt()
    quarantinedProviders: set[str] = set()

    batchStories: list[dict[str, Any]] = []
    completedBatches = 0

    def _runBatch(startIdx: int, batchItems: list[dict[str, Any]]) -> list[dict[str, Any]]:
        userPrompt = _buildBatchUserPrompt(batchItems, startIdx)
        data = callOpenRouterJson(
            [
                {"role": "system", "content": systemPrompt},
                {"role": "user", "content": userPrompt},
            ],
            model=resolvedModel,
            apiKey=apiKey,
            maxTokens=6000,
            quarantinedProviders=quarantinedProviders,
        )
        rawStories = data.get("stories") if isinstance(data.get("stories"), list) else []
        return _attachSourcesAndAlerts(rawStories, articlesByIdx, watchlist)

    with ThreadPoolExecutor(max_workers=min(MAX_CONCURRENT_BATCHES, len(batches))) as executor:
        futures = {
            executor.submit(_runBatch, startIdx, batchItems): startIdx
            for startIdx, batchItems in batches
        }
        for future in as_completed(futures):
            completedBatches += 1
            batchResult = future.result()
            batchStories.extend(batchResult)
            if progressCallback:
                progressCallback(
                    "Analysing with OpenRouter",
                    f"Completed batch {completedBatches}/{len(batches)} ({len(batchStories)} qualifying publications)...",
                )

    if progressCallback:
        progressCallback(
            "Synthesising Executive Briefing",
            f"Consolidating {len(batchStories)} qualifying stories across 5 pillars...",
        )

    finalStories, execSummary = _consolidateAndSynthesise(
        batchStories,
        model=resolvedModel,
        apiKey=apiKey,
        quarantinedProviders=quarantinedProviders,
    )

    includedUrls = {
        str(src.get("url") or "").strip()
        for story in finalStories
        for src in (story.get("sources") or [])
        if str(src.get("url") or "").strip()
    }
    irrelevantUrls = [
        str(art.get("url") or "").strip()
        for art in articles
        if str(art.get("url") or "").strip() and str(art.get("url") or "").strip() not in includedUrls
    ]

    return {
        "executiveSummary": execSummary,
        "stories": finalStories,
        "irrelevantUrls": irrelevantUrls,
        "modelUsed": resolvedModel,
    }
