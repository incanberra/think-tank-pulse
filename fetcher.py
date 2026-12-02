"""Think-tank discovery & full-text/PDF enrichment bridge.

Wraps the battle-tested 27-source discovery engine from `tt_discovery`
(RSS/Atom feeds, source-native sitemaps & index pages, `curl_cffi` browser TLS
for Chatham House/IISS/CNAS, IISS React JSON decoding, `pypdf` PDF extraction,
and strict publisher-date provenance checks) behind the clean
`(articles, feedHealthResults)` interface shared by `app.py`, `storage.py`,
and `build_site.py`.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
import logging
import time
from typing import Any, Callable
from zoneinfo import ZoneInfo

from bs4 import BeautifulSoup
import requests

from config import INITIAL_LOOKBACK_HOURS
from tt_discovery import (
    config as tt_config,
    content_extractor,
    http_client,
    rss_parser,
    source_discovery,
)
from tt_discovery.seen_ledger import normalize_url

logger = logging.getLogger(__name__)

MAX_DISCOVERY_WORKERS: int = 6
MAX_ENRICHMENT_WORKERS: int = 6

# Pre-index tt_discovery's native source definitions by name so we preserve
# every custom `index_paths`, `content_path_patterns`, and fallback setting.
_TT_SOURCE_BY_NAME: dict[str, dict[str, Any]] = {
    src["name"]: src for src in tt_config.DISCOVERY_SOURCES
}


def _nowUtcIso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _canberraRunDateStr() -> str:
    try:
        tz = ZoneInfo(tt_config.TIMEZONE_CANBERRA)
        return datetime.now(tz).strftime("%Y-%m-%d")
    except Exception:
        return datetime.now(timezone(timedelta(hours=11))).strftime("%Y-%m-%d")


def _extractPublishedIso(item: dict[str, Any]) -> str | None:
    """Extract an ISO-8601 publication timestamp from a tt_discovery item if present."""
    for key in ("published_at_verified", "published_at", "date"):
        val = item.get(key)
        if not val:
            continue
        if isinstance(val, datetime):
            return val.astimezone(timezone.utc).isoformat()
        text = str(val).strip()
        if not text:
            continue
        parsed = content_extractor.parse_date(text)
        if parsed is not None:
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=timezone.utc)
            return parsed.astimezone(timezone.utc).isoformat()
    return None


def _pollSingleRssFeed(
    source: dict[str, Any],
    runDateStr: str,
    coverageHours: int,
) -> tuple[list[dict[str, Any]], int | None, str | None]:
    """Poll one RSS/Atom feed using tt_discovery's http_client and date rules."""
    rssUrl = source.get("rssUrl")
    if not rssUrl:
        return [], None, None

    institution = source["name"]
    startDt, endDt = content_extractor.coverage_window(runDateStr, coverageHours, institution)

    session = requests.Session()
    session.headers.update(rss_parser.HEADERS)

    try:
        resp = http_client.get(rssUrl, session=session, timeout=20, verify=False)
        statusCode = int(resp.status_code)
        if statusCode != 200:
            return [], statusCode, f"HTTP {statusCode}"

        soup = BeautifulSoup(resp.content, "xml")
        entries = soup.find_all("item")
        isAtom = False
        if not entries:
            entries = soup.find_all("entry")
            isAtom = True
        if not entries:
            soup = BeautifulSoup(resp.content, "html.parser")
            entries = soup.find_all("item") or soup.find_all("entry")

        discovered: list[dict[str, Any]] = []
        for entry in entries:
            linkTag = entry.find("link")
            urlStr = ""
            if linkTag:
                if isAtom and linkTag.get("href"):
                    urlStr = str(linkTag.get("href")).strip()
                else:
                    urlStr = linkTag.get_text(strip=True)
            if not urlStr:
                continue

            titleTag = entry.find("title")
            titleStr = titleTag.get_text(" ", strip=True) if titleTag else ""
            if not titleStr:
                continue

            pubDateTag = (
                entry.find("pubDate")
                or entry.find("published")
                or entry.find("dc:date")
                or entry.find("date")
            )
            updatedTag = entry.find("updated")
            pubDt = rss_parser.parse_feed_date(pubDateTag.get_text(strip=True)) if pubDateTag else None
            updatedDt = rss_parser.parse_feed_date(updatedTag.get_text(strip=True)) if updatedTag else None

            effectiveDt = pubDt or updatedDt
            # Enforce coverage window when the feed provides a valid timestamp.
            if effectiveDt is not None:
                if effectiveDt < startDt or effectiveDt > endDt + timedelta(hours=24):
                    continue

            descTag = entry.find("description") or entry.find("summary") or entry.find("content")
            descRaw = descTag.get_text(" ", strip=True) if descTag else ""
            if "<" in descRaw and ">" in descRaw:
                descRaw = BeautifulSoup(descRaw, "html.parser").get_text(" ", strip=True)

            guidTag = entry.find("guid") or entry.find("id")
            guidStr = guidTag.get_text(strip=True) if guidTag else urlStr

            authorTag = entry.find("dc:creator") or entry.find("author")
            authorStr = authorTag.get_text(" ", strip=True) if authorTag else ""

            discovered.append({
                "title": titleStr,
                "institution": institution,
                "url": urlStr,
                "guid": guidStr,
                "author": authorStr,
                "summary": descRaw,
                "raw_summary": descRaw,
                "published_at": pubDt,
                "date": pubDt.strftime("%Y-%m-%d") if pubDt else "",
                "date_source": "rss_published" if pubDt else ("rss_updated_only" if updatedDt else ""),
                "modified_at": updatedDt.isoformat() if updatedDt else "",
                "modified_date_source": "rss_updated" if updatedDt else "",
                "source_domain": source.get("domain", ""),
                "discovery_method": "rss",
                "discovery_methods": ["rss"],
            })

        return discovered, statusCode, None
    except Exception as exc:
        return [], None, f"{type(exc).__name__}: {str(exc)[:140]}"


def _pollSingleNativeSource(
    source: dict[str, Any],
    runDateStr: str,
    coverageHours: int,
) -> tuple[list[dict[str, Any]], int | None, str | None]:
    """Run tt_discovery's native sitemap + index-page discovery for one think tank."""
    ttDef = _TT_SOURCE_BY_NAME.get(source["name"])
    if ttDef is None:
        ttDef = {
            "name": source["name"],
            "domain": source.get("domain", ""),
            "base_url": source.get("baseUrl") or source.get("url", ""),
            "index_paths": source.get("indexPaths", ["/"]),
            "content_path_patterns": source.get("contentPathPatterns", []),
            "methods": ["page_extract"],
        }

    try:
        sitemapItems, sitemapStatus, _ = source_discovery.scan_sitemaps(
            ttDef, runDateStr, coverageHours
        )
        indexItems, indexStatus, _ = source_discovery.scan_index_pages(
            ttDef, runDateStr, coverageHours
        )

        merged: dict[str, dict[str, Any]] = {}
        for item in sitemapItems + indexItems:
            key = normalize_url(item.get("url", ""))
            if not key:
                continue
            if key in merged:
                source_discovery.merge_candidate(merged[key], item)
            else:
                merged[key] = item

        cappedItems, _ = source_discovery.cap_source_candidates(list(merged.values()))
        # Detect total access failure if both sitemap and index failed with no candidates.
        combinedStatus = f"{sitemapStatus}; {indexStatus}".lower()
        if not cappedItems and ("failed" in combinedStatus or "blocked" in combinedStatus or "403" in combinedStatus):
            return [], 403 if "403" in combinedStatus else None, f"Native discovery limited ({sitemapStatus}; {indexStatus})"[:180]
        return cappedItems, 200, None
    except Exception as exc:
        return [], None, f"{type(exc).__name__}: {str(exc)[:140]}"


def _toPipelineArticle(rawItem: dict[str, Any], source: dict[str, Any]) -> dict[str, Any]:
    """Convert a tt_discovery item into the scanner's standardised article dict."""
    url = str(rawItem.get("url") or "").strip()
    title = str(rawItem.get("title") or "").strip()
    rawSummary = str(rawItem.get("raw_summary") or rawItem.get("summary") or "").strip()
    publishedIso = _extractPublishedIso(rawItem)

    return {
        "sourceId": source["id"],
        "sourceName": source["name"],
        "sourceUrl": source.get("url") or source.get("baseUrl") or "",
        "region": source.get("region", "Global"),
        "defaultFocus": source.get("defaultFocus", "Economic Security"),
        "discoveryMethod": rawItem.get("discovery_method", source.get("discoveryMode", "native")),
        "url": url,
        "guid": str(rawItem.get("guid") or url),
        "title": title,
        "author": str(rawItem.get("author") or "").strip(),
        "publishedAt": publishedIso,
        "rawSummary": rawSummary,
        "fullText": "",
        "itemType": str(rawItem.get("item_type") or "article"),
        "dateSource": str(rawItem.get("date_source") or ""),
        "dateStatus": str(rawItem.get("date_status") or ""),
        "_rawTtItem": rawItem,
    }


def _pollOneSource(
    source: dict[str, Any],
    runDateStr: str,
    coverageHours: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Discover candidates for one configured think tank and build its health record."""
    started = time.monotonic()
    checkedAt = _nowUtcIso()

    itemsByUrl: dict[str, dict[str, Any]] = {}
    statusCode: int | None = None
    errors: list[str] = []

    hasRss = bool(source.get("rssUrl"))
    runNative = (not hasRss) or bool(source.get("nativeAlongsideFeed"))

    if hasRss:
        rssItems, rssStatus, rssErr = _pollSingleRssFeed(source, runDateStr, coverageHours)
        if rssStatus is not None:
            statusCode = rssStatus
        if rssErr:
            errors.append(f"RSS: {rssErr}")
        for item in rssItems:
            key = normalize_url(item.get("url", ""))
            if key:
                itemsByUrl[key] = item

    if runNative:
        nativeItems, nativeStatus, nativeErr = _pollSingleNativeSource(source, runDateStr, coverageHours)
        if statusCode is None and nativeStatus is not None:
            statusCode = nativeStatus
        elif nativeStatus == 200 and statusCode is None:
            statusCode = 200
        if nativeErr and not itemsByUrl:
            errors.append(nativeErr)
        for item in nativeItems:
            key = normalize_url(item.get("url", ""))
            if key and key not in itemsByUrl:
                itemsByUrl[key] = item

    latencyMs = int(round((time.monotonic() - started) * 1000))
    articles = [_toPipelineArticle(raw, source) for raw in itemsByUrl.values() if raw.get("url") and raw.get("title")]

    errorMsg = "; ".join(errors) if (errors and not articles) else None
    if articles and (statusCode is None or statusCode >= 400):
        statusCode = 200

    health = {
        "sourceId": source["id"],
        "sourceName": source["name"],
        "feedUrl": source.get("url") or source.get("baseUrl") or "",
        "status": statusCode,
        "itemsFetched": len(articles),
        "latencyMs": latencyMs,
        "error": errorMsg,
        "checkedAt": checkedAt,
    }
    return articles, health


def fetchAllFeeds(
    sources: list[dict[str, Any]],
    lookbackHours: int | None = None,
    progressCallback: Callable[[str, str], None] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Poll all enabled think tanks concurrently (RSS + native sitemaps/index pages).

    Signature mirrors the mining scanner's `fetchAllFeeds` so `app.py` and
    `build_site.py` orchestrate both scanners identically.
    """
    enabledSources = [src for src in sources if src.get("enabled", True)]
    if not enabledSources:
        return [], []

    coverageHours = int(lookbackHours or INITIAL_LOOKBACK_HOURS)
    runDateStr = _canberraRunDateStr()

    allArticles: list[dict[str, Any]] = []
    healthResults: list[dict[str, Any]] = []
    completed = 0

    with ThreadPoolExecutor(max_workers=MAX_DISCOVERY_WORKERS) as executor:
        futureToSource = {
            executor.submit(_pollOneSource, src, runDateStr, coverageHours): src
            for src in enabledSources
        }
        for future in as_completed(futureToSource):
            src = futureToSource[future]
            completed += 1
            try:
                srcArticles, srcHealth = future.result()
                allArticles.extend(srcArticles)
                healthResults.append(srcHealth)
            except Exception as exc:
                logger.warning("Discovery failed for %s: %s", src.get("name"), exc)
                healthResults.append({
                    "sourceId": src["id"],
                    "sourceName": src["name"],
                    "feedUrl": src.get("url") or "",
                    "status": None,
                    "itemsFetched": 0,
                    "latencyMs": 0,
                    "error": f"{type(exc).__name__}: {str(exc)[:140]}",
                    "checkedAt": _nowUtcIso(),
                })
            if progressCallback:
                progressCallback(
                    "Discovering Think Tanks",
                    f"Polled {completed}/{len(enabledSources)} sources ({len(allArticles)} raw candidates)...",
                )

    # Preserve original sources.json display ordering in Feed Health table.
    orderIndex = {src["id"]: idx for idx, src in enumerate(enabledSources)}
    healthResults.sort(key=lambda row: orderIndex.get(row["sourceId"], 999))
    return allArticles, healthResults


def _enrichSingleArticle(
    article: dict[str, Any],
    runDateStr: str,
    coverageHours: int,
) -> dict[str, Any] | None:
    """Fetch full HTML/PDF text and validate publisher publication date."""
    rawItem = dict(article.get("_rawTtItem") or {})
    rawItem.setdefault("url", article.get("url", ""))
    rawItem.setdefault("title", article.get("title", ""))
    rawItem.setdefault("institution", article.get("sourceName", ""))
    rawItem.setdefault("summary", article.get("rawSummary", ""))
    rawItem.setdefault("raw_summary", article.get("rawSummary", ""))

    try:
        enrichedTt = content_extractor.enrich_item(
            rawItem,
            run_date_str=runDateStr,
            coverage_hours=coverageHours,
            fetch_pages=True,
        )
    except Exception as exc:
        logger.debug("Enrichment error for %s: %s", article.get("url"), exc)
        enriched = dict(article)
        enriched.pop("_rawTtItem", None)
        return enriched

    dateStatus = str(enrichedTt.get("date_status") or "")
    # Drop items explicitly verified as stale / outside the coverage window so
    # archival links on think-tank homepages never pollute daily briefings.
    if dateStatus in {"out_of_window", "out_of_window_stale", "stale"}:
        return None

    updated = dict(article)
    updated.pop("_rawTtItem", None)

    canonicalUrl = str(enrichedTt.get("canonical_url") or "").strip()
    if canonicalUrl.startswith(("http://", "https://")):
        updated["url"] = canonicalUrl

    extractedTitle = str(enrichedTt.get("title") or "").strip()
    if extractedTitle and len(extractedTitle) >= len(updated.get("title") or ""):
        updated["title"] = extractedTitle

    extractedText = str(enrichedTt.get("extracted_text") or "").strip()
    if extractedText:
        updated["fullText"] = extractedText

    verifiedIso = _extractPublishedIso(enrichedTt)
    if verifiedIso:
        updated["publishedAt"] = verifiedIso

    if enrichedTt.get("author"):
        updated["author"] = str(enrichedTt["author"]).strip()
    if enrichedTt.get("item_type"):
        updated["itemType"] = str(enrichedTt["item_type"]).strip()

    updated["dateStatus"] = dateStatus
    updated["dateSource"] = str(enrichedTt.get("date_source") or updated.get("dateSource") or "")
    updated["paywallDetected"] = bool(enrichedTt.get("paywall_detected", False))
    updated["evidenceQuality"] = str(enrichedTt.get("evidence_quality") or "sufficient")
    return updated


def enrichArticlesWithFullText(
    articles: list[dict[str, Any]],
    lookbackHours: int | None = None,
    progressCallback: Callable[[str, str], None] | None = None,
) -> list[dict[str, Any]]:
    """Enrich unseen think-tank candidates with full HTML/PDF text and verified dates."""
    if not articles:
        return []

    coverageHours = int(lookbackHours or INITIAL_LOOKBACK_HOURS)
    runDateStr = _canberraRunDateStr()
    enrichedArticles: list[dict[str, Any]] = []
    completed = 0

    with ThreadPoolExecutor(max_workers=MAX_ENRICHMENT_WORKERS) as executor:
        futureToArticle = {
            executor.submit(_enrichSingleArticle, art, runDateStr, coverageHours): art
            for art in articles
        }
        for future in as_completed(futureToArticle):
            completed += 1
            try:
                result = future.result()
                if result is not None:
                    enrichedArticles.append(result)
            except Exception as exc:
                logger.warning("Enrichment worker failed: %s", exc)
            if progressCallback and (completed % 5 == 0 or completed == len(articles)):
                progressCallback(
                    "Extracting Articles & PDFs",
                    f"Enriched {completed}/{len(articles)} unseen publications ({len(enrichedArticles)} in window)...",
                )

    return enrichedArticles
