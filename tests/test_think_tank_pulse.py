"""Offline unit & integration tests for Think Tank Economic Security Pulse."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import app as app_module
import build_site
import config
import fetcher
import renderer
from storage import ScannerStorage, canonicaliseUrl
import summariser


class TestConfigAndPolicy(unittest.TestCase):
    def test_all_27_think_tanks_configured(self) -> None:
        sources = config.loadSources()
        self.assertEqual(len(sources), 27)
        rssSources = [s for s in sources if s.get("rssUrl")]
        nativeSources = [s for s in sources if not s.get("rssUrl")]
        self.assertEqual(len(rssSources), 9)
        self.assertEqual(len(nativeSources), 18)

    def test_no_haiku_policy_enforced(self) -> None:
        self.assertEqual(config.assertModelAllowed("z-ai/glm-5.3-flash"), "z-ai/glm-5.3-flash")
        for forbidden in (
            "anthropic/claude-3.5-haiku",
            "anthropic/claude-haiku-5.5",
            "Claude-Haiku",
        ):
            with self.assertRaises(ValueError):
                config.assertModelAllowed(forbidden)

    def test_watchlist_matching(self) -> None:
        matches = config.matchWatchlistAlerts(
            ["Canberra tightens export controls on rare earths under AUKUS Pillar 2"]
        )
        self.assertIn("Australia", matches)
        self.assertIn("AUKUS", matches)
        self.assertIn("Export Controls", matches)
        self.assertIn("Critical Minerals", matches)


class TestStorageAndDedup(unittest.TestCase):
    def test_strict_unseen_delta_deduplication(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dbPath = Path(tmp) / "scanner.db"
            store = ScannerStorage(dbPath=dbPath)
            nowIso = datetime.now(timezone.utc).isoformat()
            itemA = {
                "sourceId": "csis",
                "sourceName": "CSIS",
                "url": "https://www.csis.org/analysis/chip-controls?utm_source=rss",
                "guid": "csis-1",
                "title": "US Expands Semiconductor Export Controls",
                "publishedAt": nowIso,
            }
            unseen1, older1 = store.filterUnseenItems([itemA], lookbackHours=48)
            self.assertEqual(len(unseen1), 1)
            self.assertEqual(len(older1), 0)

            store.markItemsSeen(unseen1, wasRelevant=True)

            # Same URL with different tracking params must be skipped.
            itemADup = dict(itemA, url="https://www.csis.org/analysis/chip-controls/?fbclid=abc")
            unseen2, _ = store.filterUnseenItems([itemADup], lookbackHours=48)
            self.assertEqual(len(unseen2), 0)
            self.assertEqual(
                canonicaliseUrl(itemA["url"]),
                canonicaliseUrl(itemADup["url"]),
            )


class TestOpenRouterSummariser(unittest.TestCase):
    def test_batch_analysis_consolidation_and_irrelevant_filtering(self) -> None:
        nowIso = datetime.now(timezone.utc).isoformat()
        sampleArticles = [
            {
                "sourceName": "Center for Strategic and International Studies (CSIS)",
                "url": "https://www.csis.org/analysis/semiconductor-chokepoints",
                "title": "New Allied Semiconductor Export Controls",
                "publishedAt": nowIso,
                "fullText": "Export controls on lithography tools reshape supply chains and TSMC capacity.",
            },
            {
                "sourceName": "Peterson Institute for International Economics (PIIE)",
                "url": "https://www.piie.com/blogs/realtime-economics/2026/allied-chip-rules",
                "title": "Economic Impact of New Allied Chip Rules",
                "publishedAt": nowIso,
                "fullText": "PIIE analyses the same allied semiconductor export control package.",
            },
            {
                "sourceName": "Lowy Institute",
                "url": "https://www.lowyinstitute.org/the-interpreter/unrelated-domestic-note",
                "title": "Unrelated Local Cultural Festival",
                "publishedAt": nowIso,
                "fullText": "A routine cultural commentary with no economic security mechanism.",
            },
        ]

        stage1Resp = {
            "stories": [
                {
                    "headline": "Allied Semiconductor Export Controls Tighten Lithography Access",
                    "pillar": "emerging_tech",
                    "topics": ["Emerging Technologies", "Export Controls and Sanctions"],
                    "impact": "High",
                    "summary": "CSIS analyses expanded allied controls on advanced lithography equipment.",
                    "whyItMatters": "Further concentrates high-end chipmaking chokepoints across Indo-Pacific partners.",
                    "entities": ["US", "Japan", "Netherlands", "TSMC"],
                    "sourceIndices": [1],
                },
                {
                    "headline": "Economic Costs of Allied Chip Export Restrictions",
                    "pillar": "trade_coercion",
                    "topics": ["Export Controls and Sanctions"],
                    "impact": "Medium",
                    "summary": "PIIE evaluates trade diversion effects of the same allied chip export rules.",
                    "whyItMatters": "Signals compliance costs for allied semiconductor equipment exporters.",
                    "entities": ["US", "ASML"],
                    "sourceIndices": [2],
                },
            ],
            "excludedCount": 1,
        }
        stage2Resp = {
            "mergeGroups": [[1, 2]],
            "executiveSummary": {
                "leadTakeaway": "Allied semiconductor export controls dominate this edition's economic-security research.",
                "trade_coercion": "Export control coordination intensifies across allied jurisdictions.",
                "critical_minerals": "No new critical minerals publications in this window.",
                "emerging_tech": "CSIS and PIIE assess tightened lithography restrictions.",
                "energy_infra": "No new energy or infrastructure publications in this window.",
                "geoeconomics_finance": "No new FDI or financial-statecraft publications in this window.",
            },
        }

        with patch.object(summariser, "callOpenRouterJson", side_effect=[stage1Resp, stage2Resp]):
            result = summariser.summariseUnseenArticles(sampleArticles, apiKey="test-key")

        self.assertEqual(result["modelUsed"], "z-ai/glm-5.3-flash")
        self.assertEqual(len(result["stories"]), 1)
        merged = result["stories"][0]
        self.assertEqual(len(merged["sources"]), 2)
        self.assertEqual(merged["impactLevel"], "High")
        self.assertIn("Semiconductors", merged["alertMatches"])
        self.assertIn("Export Controls", merged["alertMatches"])
        self.assertEqual(
            result["irrelevantUrls"],
            ["https://www.lowyinstitute.org/the-interpreter/unrelated-domestic-note"],
        )

    def test_summariser_rejects_haiku_model(self) -> None:
        with self.assertRaises(ValueError):
            summariser.summariseUnseenArticles([], model="anthropic/claude-haiku-5.5")


class TestFetcherAndSiteBuild(unittest.TestCase):
    def test_enrichment_drops_stale_items(self) -> None:
        articles = [
            {
                "sourceId": "csis",
                "sourceName": "CSIS",
                "url": "https://www.csis.org/analysis/old-piece",
                "title": "Old Archive Piece",
                "rawSummary": "",
                "_rawTtItem": {"url": "https://www.csis.org/analysis/old-piece", "title": "Old Archive Piece"},
            },
            {
                "sourceId": "lowy",
                "sourceName": "Lowy Institute",
                "url": "https://www.lowyinstitute.org/fresh-piece",
                "title": "Fresh Policy Brief",
                "rawSummary": "",
                "_rawTtItem": {"url": "https://www.lowyinstitute.org/fresh-piece", "title": "Fresh Policy Brief"},
            },
        ]

        def fakeEnrich(item, run_date_str, coverage_hours=None, fetch_pages=True):
            if "old-piece" in item["url"]:
                return {"date_status": "out_of_window", "extracted_text": "Old text"}
            return {
                "date_status": "in_window",
                "published_at_verified": datetime.now(timezone.utc).isoformat(),
                "extracted_text": "Fresh economic security analysis on Australian critical minerals.",
                "canonical_url": item["url"],
            }

        with patch.object(fetcher.content_extractor, "enrich_item", side_effect=fakeEnrich):
            enriched = fetcher.enrichArticlesWithFullText(articles, lookbackHours=48)

        self.assertEqual(len(enriched), 1)
        self.assertEqual(enriched[0]["sourceName"], "Lowy Institute")
        self.assertIn("critical minerals", enriched[0]["fullText"])

    def test_dashboard_standalone_and_static_site_build(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmpDir = Path(tmp)
            dbPath = tmpDir / "scanner.db"
            reportsDir = tmpDir / "reports"
            distDir = tmpDir / "dist"
            store = ScannerStorage(dbPath=dbPath)

            nowIso = datetime.now(timezone.utc).isoformat()
            runId = store.createScanRun(startedAt=nowIso)
            store.recordFeedHealth([
                {
                    "sourceId": "lowy-institute",
                    "sourceName": "Lowy Institute",
                    "feedUrl": "https://www.lowyinstitute.org/feed",
                    "status": 200,
                    "itemsFetched": 4,
                    "latencyMs": 320,
                    "error": None,
                    "checkedAt": nowIso,
                }
            ])
            store.completeScanRun(
                runId=runId,
                stats={
                    "completedAt": nowIso,
                    "status": "completed",
                    "feedsChecked": 27,
                    "rawItemsFound": 42,
                    "newItemsProcessed": 12,
                    "storiesPublished": 1,
                    "error": None,
                },
                executiveSummary={
                    "leadTakeaway": "Australia and Japan deepen critical minerals supply-chain resilience.",
                    "trade_coercion": "No new coercion developments.",
                    "critical_minerals": "Lowy examines rare-earth refining partnerships.",
                    "emerging_tech": "No new emerging-tech publications.",
                    "energy_infra": "No new energy developments.",
                    "geoeconomics_finance": "No new FDI developments.",
                },
                stories=[
                    {
                        "headline": "Australia and Japan Expand Rare Earths Processing Pact",
                        "pillar": "critical_minerals",
                        "impactLevel": "High",
                        "summary": "Canberra and Tokyo expand joint financing for non-Chinese rare-earth separation.",
                        "whyItMatters": "Reduces single-supplier concentration for defence and clean-tech magnets.",
                        "commodities": ["Critical Minerals"],
                        "entities": ["Australia", "Japan"],
                        "sources": [
                            {
                                "sourceName": "Lowy Institute",
                                "url": "https://www.lowyinstitute.org/rare-earths-pact",
                                "title": "Australia and Japan Expand Rare Earths Processing Pact",
                                "publishedAt": nowIso,
                            }
                        ],
                        "publishedAt": nowIso,
                    }
                ],
            )

            # 1. Verify standalone HTML report rendering
            hydrated = store.getScanRun(runId)
            reportPath = renderer.renderStandaloneReport(
                scanRun=hydrated,
                feedHealth=store.getFeedHealth(),
                outputDir=reportsDir,
            )
            self.assertTrue(reportPath.exists())
            htmlText = reportPath.read_text(encoding="utf-8")
            self.assertIn("Think Tank Economic Security Pulse", htmlText)
            self.assertNotIn("<title>Latest Minerals News", htmlText)
            self.assertIn("Australia and Japan Expand Rare Earths Processing Pact", htmlText)
            self.assertIn("MAIN BRIEF", htmlText)
            self.assertNotIn('<section class="watchlist-alerts-section', htmlText)
            self.assertNotIn('id="alertsOnlyToggle"', htmlText)

            # 2. Verify multi-edition static site build for GitHub Pages
            build_site.buildStaticSite(
                outputDir=distDir,
                dbPath=dbPath,
                workflowUrl="https://github.com/incanberra/think-tank-pulse/actions",
            )
            self.assertTrue((distDir / "index.html").exists())
            self.assertTrue((distDir / ".nojekyll").exists())
            self.assertTrue((distDir / "editions" / f"edition_{runId}.html").exists())

            # 3. Verify Flask dashboard route renders cleanly
            app_module.app.config["TESTING"] = True
            app_module.app.config["DB_PATH"] = dbPath
            app_module.app.config["REPORTS_DIR"] = reportsDir
            client = app_module.app.test_client()
            resp = client.get("/")
            self.assertEqual(resp.status_code, 200)
            body = resp.get_data(as_text=True)
            self.assertIn("Think Tank Economic Security Pulse", body)
            self.assertIn("Trade, Coercion &amp; Sanctions", body)


if __name__ == "__main__":
    unittest.main()
