"""Central configuration, paths, OpenRouter model policy, and economic-security pillars.

Centralising these constants ensures the discovery/extraction layer, OpenRouter
summariser, standalone HTML renderer, static site builder, and Flask dashboard
share identical paths, lookback windows, pillar metadata, and model safeguards.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import re

from dotenv import load_dotenv

load_dotenv()

BASE_DIR: Path = Path(__file__).resolve().parent
DATA_DIR: Path = BASE_DIR / "data"
DB_PATH: Path = DATA_DIR / "scanner.db"
REPORTS_DIR: Path = BASE_DIR / "reports"
SOURCES_PATH: Path = BASE_DIR / "sources.json"
WATCHLIST_PATH: Path = BASE_DIR / "watchlist.json"

# First-run lookback window (matches think_tank_scan_shareable's 48h baseline).
INITIAL_LOOKBACK_HOURS: int = 48

# Hard safety ceiling: archive items older than 14 days are seeded as seen
# rather than sent to the LLM as new publications.
MAX_ITEM_AGE_DAYS: int = 14

# Minimum RSS/excerpt word count before fetching the full article/PDF page.
MIN_EXCERPT_WORDS_FOR_SKIP: int = 220

# OpenRouter configuration — owner policy strictly prohibits Anthropic Haiku models.
OPENROUTER_API_KEY: str = os.getenv("OPENROUTER_API_KEY", "").strip()
OPENROUTER_MODEL: str = os.getenv("OPENROUTER_MODEL", "z-ai/glm-5.3-flash").strip() or "z-ai/glm-5.3-flash"
FORBIDDEN_MODEL_SUBSTRINGS: tuple[str, ...] = ("haiku",)

# Preferred OpenRouter routing for z-ai/glm-5.3-flash (matching think_tank_scan_shareable).
REVIEW_PROVIDER_ORDER: str = os.getenv("REVIEW_PROVIDER_ORDER", "").strip()
REVIEW_REASONING_EFFORT: str = os.getenv("REVIEW_REASONING_EFFORT", "").strip()


def assertModelAllowed(modelName: str) -> str:
    """Enforce owner model policy: reject any Anthropic Haiku model string."""
    cleaned = (modelName or "").strip()
    if not cleaned:
        cleaned = OPENROUTER_MODEL
    lowered = cleaned.lower()
    for forbidden in FORBIDDEN_MODEL_SUBSTRINGS:
        if forbidden in lowered:
            raise ValueError(
                f"Model '{cleaned}' is prohibited by owner policy (never use Anthropic Haiku). "
                "Use 'z-ai/glm-5.3-flash' or another non-Haiku OpenRouter model."
            )
    return cleaned


# Five UI pillars grouping the 14 economic-security topics cleanly for senior readers.
PILLAR_META: dict[str, dict[str, str]] = {
    "trade_coercion": {
        "label": "Trade, Coercion & Sanctions",
        "pulseLabel": "Trade & Sanctions",
        "accent": "#9a3412",
        "description": (
            "Economic coercion, export controls, sanctions, tariffs, "
            "reshoring, and friendshoring."
        ),
    },
    "critical_minerals": {
        "label": "Critical Minerals & Supply",
        "pulseLabel": "Critical Minerals",
        "accent": "#0d746b",
        "description": (
            "Critical minerals, rare earths, strategic bottlenecks, "
            "and other critical supply-chain dependencies."
        ),
    },
    "emerging_tech": {
        "label": "Emerging Tech & IP",
        "pulseLabel": "Emerging Tech & IP",
        "accent": "#6d28d9",
        "description": (
            "Semiconductors, strategic AI compute, technology controls, "
            "IP theft, and economic espionage."
        ),
    },
    "energy_infra": {
        "label": "Energy, Food & Infra",
        "pulseLabel": "Energy & Infra",
        "accent": "#1d4ed8",
        "description": (
            "Energy security and transition dependencies, food and water "
            "security, and critical infrastructure protection."
        ),
    },
    "geoeconomics_finance": {
        "label": "Geoeconomics & Finance",
        "pulseLabel": "Geoeconomics & FDI",
        "accent": "#b45309",
        "description": (
            "FDI screening, outbound investment controls, currency "
            "weaponisation, and sovereign debt leverage."
        ),
    },
}

# Mapping from the 14 canonical economic-security topics to the 5 UI pillars.
TOPIC_TO_PILLAR: dict[str, str] = {
    "Economic Coercion": "trade_coercion",
    "Export Controls and Sanctions": "trade_coercion",
    "Reshoring and Friendshoring": "trade_coercion",
    "Critical Minerals": "critical_minerals",
    "other Critical Dependencies": "critical_minerals",
    "Other Critical Dependencies": "critical_minerals",
    "Emerging Technologies": "emerging_tech",
    "Intellectual Property (IP) Theft": "emerging_tech",
    "Economic Espionage": "emerging_tech",
    "Energy Independence and Transition": "energy_infra",
    "Food and Water Security": "energy_infra",
    "Critical Infrastructure Protection": "energy_infra",
    "Foreign Direct Investment (FDI) Screening": "geoeconomics_finance",
    "Weaponisation of Currency": "geoeconomics_finance",
    "Sovereign Debt and Debt-Trap Diplomacy": "geoeconomics_finance",
}

CANONICAL_TOPICS: tuple[str, ...] = (
    "Critical Minerals",
    "Economic Coercion",
    "Export Controls and Sanctions",
    "Reshoring and Friendshoring",
    "Other Critical Dependencies",
    "Emerging Technologies",
    "Intellectual Property (IP) Theft",
    "Economic Espionage",
    "Energy Independence and Transition",
    "Food and Water Security",
    "Critical Infrastructure Protection",
    "Foreign Direct Investment (FDI) Screening",
    "Weaponisation of Currency",
    "Sovereign Debt and Debt-Trap Diplomacy",
)

TOPIC_SHORT_LABELS: dict[str, str] = {
    "Critical Minerals": "Critical Minerals",
    "Economic Coercion": "Economic Coercion",
    "Export Controls and Sanctions": "Export Controls & Sanctions",
    "Reshoring and Friendshoring": "Reshoring & Friendshoring",
    "Other Critical Dependencies": "Critical Dependencies",
    "other Critical Dependencies": "Critical Dependencies",
    "Emerging Technologies": "Emerging Tech",
    "Intellectual Property (IP) Theft": "IP Theft",
    "Economic Espionage": "Economic Espionage",
    "Energy Independence and Transition": "Energy & Transition",
    "Food and Water Security": "Food & Water Security",
    "Critical Infrastructure Protection": "Critical Infrastructure",
    "Foreign Direct Investment (FDI) Screening": "FDI Screening",
    "Weaponisation of Currency": "Currency Weaponisation",
    "Sovereign Debt and Debt-Trap Diplomacy": "Sovereign Debt",
}


def loadSources(sourcesPath: Path = SOURCES_PATH) -> list[dict]:
    """Load declarative think-tank source definitions from JSON on disk."""
    resolvedPath = Path(sourcesPath)
    if not resolvedPath.exists():
        return []
    with resolvedPath.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, list):
        raise ValueError(f"Expected a JSON array of source objects in {resolvedPath}")
    return data


def saveSources(sources: list[dict], sourcesPath: Path = SOURCES_PATH) -> None:
    """Persist updated think-tank source definitions atomically."""
    resolvedPath = Path(sourcesPath)
    resolvedPath.parent.mkdir(parents=True, exist_ok=True)
    tempPath = resolvedPath.with_suffix(".json.tmp")
    with tempPath.open("w", encoding="utf-8") as handle:
        json.dump(sources, handle, indent=4, ensure_ascii=False)
        handle.write("\n")
    tempPath.replace(resolvedPath)


DEFAULT_WATCHLIST: list[dict] = [
    {"id": "australia", "label": "Australia", "type": "Country", "aliases": ["Australia", "Australian", "Canberra"]},
    {"id": "aukus", "label": "AUKUS", "type": "Alliance", "aliases": ["AUKUS"]},
    {"id": "taiwan", "label": "Taiwan", "type": "Flashpoint", "aliases": ["Taiwan", "Taiwan Strait", "TSMC"]},
    {"id": "critical-minerals", "label": "Critical Minerals", "type": "Theme", "aliases": ["critical minerals", "rare earths"]},
    {"id": "export-controls", "label": "Export Controls", "type": "Instrument", "aliases": ["export controls", "entity list"]},
]


def loadWatchlist(watchlistPath: Path = WATCHLIST_PATH) -> list[dict]:
    """Load the priority strategic watchlist from JSON on disk."""
    resolvedPath = Path(watchlistPath)
    if not resolvedPath.exists():
        return list(DEFAULT_WATCHLIST)
    with resolvedPath.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, list):
        return list(DEFAULT_WATCHLIST)
    return data


def matchWatchlistAlerts(
    textParts: list[str],
    watchlist: list[dict] | None = None,
) -> list[str]:
    """Return canonical watchlist labels matched across story text fragments."""
    activeWatchlist = watchlist if watchlist is not None else loadWatchlist()
    combinedText = " \n ".join(str(part) for part in textParts if part)
    if not combinedText.strip():
        return []

    matchedLabels: list[str] = []
    for entry in activeWatchlist:
        if not isinstance(entry, dict):
            continue
        label = str(entry.get("label") or "").strip()
        if not label:
            continue
        rawAliases = entry.get("aliases") or [label]
        aliases = [str(a).strip() for a in rawAliases if str(a).strip()]
        if label not in aliases:
            aliases.insert(0, label)

        for alias in aliases:
            pattern = rf"(?<!\w){re.escape(alias)}(?:'s|\u2019s)?(?!\w)"
            if re.search(pattern, combinedText, flags=re.IGNORECASE):
                matchedLabels.append(label)
                break

    return matchedLabels
