# Think Tank Economic Security Pulse

A Python + Flask + GitHub Pages intelligence scanner monitoring **27 global think tanks** for economic-security research. It combines the battle-tested 27-source discovery and extraction engine from `think_tank_scan_shareable` (RSS/Atom feeds, source-native sitemaps & index pages, `curl_cffi` browser TLS for Chatham House/IISS/CNAS, IISS React JSON decoding, `pypdf` PDF extraction, and strict publisher-date validation) with the mining scanner's SQLite deduplication ledger, interactive editorial dashboard, standalone offline HTML exports, and automated GitHub Pages static site publishing.

---

## Five Economic Security Pillars (14 Canonical Topics)

- **Trade, Coercion & Sanctions** — Economic Coercion, Export Controls & Sanctions, Reshoring & Friendshoring
- **Critical Minerals & Supply** — Critical Minerals, Other Critical Dependencies
- **Emerging Tech & IP** — Emerging Technologies, Intellectual Property (IP) Theft, Economic Espionage
- **Energy, Food & Infra** — Energy Independence & Transition, Food & Water Security, Critical Infrastructure Protection
- **Geoeconomics & Finance** — FDI Screening, Weaponisation of Currency, Sovereign Debt & Debt-Trap Diplomacy

---

## Model Policy

- Uses **OpenRouter** (`OPENROUTER_API_KEY`) defaulting to **`z-ai/glm-5.3-flash`** with verified `fireworks,together` provider routing and low reasoning effort.
- **No-Haiku Safeguard:** Enforces the owner's restriction prohibiting any Anthropic Haiku model (`assertModelAllowed` raises `ValueError` immediately if any `haiku` model is configured).

---

## Quick Start

### 1. Install Dependencies

```powershell
pip install -r requirements.txt
```

### 2. Configure OpenRouter API Key

Copy `.env.example` to `.env` and set `OPENROUTER_API_KEY`, or export it in your shell:

```powershell
$env:OPENROUTER_API_KEY = "your-openrouter-api-key"
```

### 3. Run Locally (Interactive Dashboard or Headless CLI)

```powershell
# Start the interactive web dashboard at http://127.0.0.1:5000
python app.py

# Run a headless delta scan and open the offline standalone HTML briefing
python app.py --scan-only --open

# Build the multi-edition static site into dist/
python build_site.py --output-dir dist
```

---

## Deploying to GitHub Pages

1. Push this folder to a new GitHub repository (e.g. `incanberra/think-tank-pulse`).
2. Add your **`OPENROUTER_API_KEY`** under **Settings → Secrets and variables → Actions → New repository secret**.
3. Enable GitHub Pages under **Settings → Pages → Deploy from a branch → `gh-pages` / `(root)`**.
4. Trigger **Actions → Scan Think Tanks & Publish Briefing → Run workflow** for the initial 48-hour edition. Subsequent runs execute automatically on the daily schedule, persisting `data/scanner.db` on the `scanner-state` branch.

---

## Running Tests

```powershell
python -m unittest discover -s tests -v
```
