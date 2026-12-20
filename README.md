# EchoLens — Codebase Intelligence Platform

[![Try It Out](https://img.shields.io/badge/Try%20It%20Out-GitHub%20Pages-38bdf8?style=for-the-badge&logo=github)](https://codewreckpro.github.io/Echelons_Code_Analysis_Tool/)

[![Node.js](https://img.shields.io/badge/Node.js-24-339933?logo=node.js&logoColor=white)](https://nodejs.org/)
[![TypeScript](https://img.shields.io/badge/TypeScript-ESM-3178C6?logo=typescript&logoColor=white)](https://www.typescriptlang.org/)
[![Express](https://img.shields.io/badge/Express-5-000000?logo=express&logoColor=white)](https://expressjs.com/)
[![Gemini API](https://img.shields.io/badge/AI-Gemini%20API-4285F4?logo=googlegemini&logoColor=white)](https://ai.google.dev/)
[![Three.js](https://img.shields.io/badge/3D%20Map-Three.js-000000?logo=threedotjs&logoColor=white)](https://threejs.org/)
[![D3.js](https://img.shields.io/badge/Charts-D3.js-F9A03C?logo=d3dotjs&logoColor=white)](https://d3js.org/)
[![GitHub Actions](https://img.shields.io/badge/CI%2FCD-GitHub%20Actions-2088FF?logo=githubactions&logoColor=white)](https://github.com/features/actions)
[![Vercel](https://img.shields.io/badge/Serverless-Vercel-000000?logo=vercel&logoColor=white)](https://vercel.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

EchoLens analyzes public GitHub repositories for architecture health, churn hotspots, temporal coupling, contributor bus factor, 3D dependency relationships, commit evolution, and AI-guided refactoring priorities.

---

## Architecture

EchoLens uses a **two-stage hybrid analysis pipeline** running on a **GitHub Pages + Vercel Serverless + GitHub Actions** architecture (and also ships an Express server for local development and workspace analysis).

```mermaid
flowchart LR
    User["Browser UI (GitHub Pages: docs/)"]
    VercelDispatch["Vercel API: POST /api/dispatch"]
    VercelStatus["Vercel API: GET /api/status"]
    CacheCheck{"gh-pages cache matches HEAD SHA?"}
    GHActions["GitHub Actions: generate-insights.yml"]
    Stage1["Stage 1: Git & Static Analyzer"]
    Stage2["Stage 2: Gemini Structured Synthesis"]
    GHPages["gh-pages branch (docs/ + insights/)"]

    User -->|1. Submit repo URL| VercelDispatch
    VercelDispatch -->|2. Read default branch SHA| CacheCheck
    CacheCheck -->|Hit| User
    CacheCheck -->|Miss| GHActions
    User -->|Poll progress| VercelStatus
    GHActions --> Stage1 --> Stage2 --> GHPages
    GHPages -->|3. Fetch JSON bundles| User
```

### Two-Stage Analysis Pipeline

1. **Stage 1 — Deterministic Static & Git Analysis (`src/services/`)**
   - Scans repository files and parses Git commit history (`git log --numstat`, diffs, and `HEAD` SHA).
   - Computes per-file cyclomatic complexity, maintainability index, TODO/FIXME counts, subsystem health scores, churn-vs-complexity danger zones, contributor bus factor / knowledge silos, temporal co-change coupling, test-to-code co-evolution, evolution timeline metrics, and 3D module dependency graphs.
   - Compresses large codebases into a bounded dossier (top ranked hotspot files, notable commit diffs, entry points, and commit digests) controlled by `config/ai.config.json`.
2. **Stage 2 — Targeted AI Synthesis (`src/services/geminiInsightsService.ts`)**
   - Uses `@google/genai` with `responseSchema` structured JSON outputs and jittered exponential backoff for retryable `429`/`5xx` errors (honoring retry-delay hints and skipping permanent failures).
   - Runs two focused calls configured in `config/ai.config.json`:
     - **Storytelling & Summary** (`gemini-3.5-flash-lite`): executive summary, chronological evolution phases, commit stories, and developer onboarding reading guide.
     - **Refactoring & Architecture** (`gemini-4-hydrogen`): prioritized refactor guides grounded in hotspot snippets and temporal coupling pairs.
   - If `GEMINI_API_KEY` is not set, Stage 1 metrics, the 3D code map, suggestions, and evolution timeline still render while the UI reports `missing_api_key`.

### Concurrency & Reliability

Multiple users can analyze repositories simultaneously without colliding or seeing stale state:

- **Per-repo queuing:** `generate-insights.yml` groups runs by repository URL (`cancel-in-progress: false`), so duplicate submissions queue cleanly instead of canceling each other; subsequent requests matching the cached `HEAD` SHA return immediately.
- **Exact run correlation (`request_id` → `run_id`):** Each dispatch generates a unique `request_id` embedded in the workflow `run-name`. `GET /api/status` matches strictly on `[request_id]` and returns the resolved `run_id` so subsequent polls query `/actions/runs/{run_id}` directly—preventing users from tracking each other's runs and reducing GitHub API calls.
- **Conflict-free `gh-pages` publishing:** Instead of bulk-pushing `docs/`, each run stages its four JSON files in `$RUNNER_TEMP` and pushes only `insights/<owner>/<repo>*.json` via a detached `git worktree` with up to 6 backoff retries (initializing an orphan `gh-pages` branch if needed).
- **Rate-limit resilience:** Gemini calls detect retryable `429`/quota/network/`5xx` errors, honor server retry-delay hints, and back off exponentially with random jitter (capped at 60s), while skipping retries for permanent `400`/`401`/`403`/`404` errors.

---

## Components & Repository Structure

```text
.
├── .github/workflows/
│   ├── generate-insights.yml     # workflow_dispatch runner: tags run-name with request_id, stages JSON, atomic gh-pages retry push
│   ├── deploy-pages.yml          # Auto-publishes docs/ frontend changes on push to master/main (keeps cached insights)
│   └── cleanup-gh-pages.yml      # Weekly Sunday cron pruning cached insights older than 7 days
├── VercelAPI/                    # Vercel Serverless root directory
│   ├── package.json
│   └── api/
│       ├── dispatch.js           # POST /api/dispatch: validates public repo, checks SHA cache, triggers workflow_dispatch with request_id
│       └── status.js             # GET /api/status: matches runs by request_id, locks onto run_id, waits for pages-build-deployment
├── config/
│   └── ai.config.json            # Central AI provider, model names, dossier token/file budgets, and retry config
├── docs/                         # Static frontend served by GitHub Pages (and Express locally)
│   ├── index.html                # 5-tab workspace: Overview, 3D Code Map, Evolution & Stories, Refactor Guide, Raw JSON
│   ├── config.js                 # Auto-switches between Vercel endpoints (GitHub Pages) and local /api/* (Express)
│   ├── css/pages.css             # Dark-slate dashboard styling
│   └── js/pages.js               # request_id/run_id polling controller, KPI tables, Three.js 3D graph, D3 timeline, JSON tree inspector
├── scripts/
│   ├── generate-insights.ts      # CLI runner outputting <repo>.json, -suggestions.json, -codemap.json, and -meta.json
│   └── cleanup-insights.mjs      # Retention cleanup script used by cleanup-gh-pages.yml
├── src/
│   ├── config/aiConfig.ts        # Loader for config/ai.config.json
│   ├── types.ts                  # Shared TypeScript interfaces for insights, codemap, suggestions, and AI payloads
│   ├── routes/                   # Express REST routers (insights, codeMap, suggestions, codeEvolution, pagesAnalyzer, etc.)
│   └── services/
│       ├── repoAnalyzer.ts       # Orchestrates Stage 1 + Stage 2 into UnifiedInsightsBundle, SuggestionsBundle, CodeMap bundle
│       ├── gitAnalysisService.ts # Filesystem scanner, git CLI parser, bus factor, temporal coupling, danger zone
│       ├── insightsService.ts    # Subsystem health, refactor alerts, resource/maintenance/complexity predictions
│       ├── codeMapService.ts     # 3D module node coordinates and import dependency links
│       ├── suggestionsService.ts # Multi-scope (project/subsystem/file/pattern) actionable suggestions
│       ├── storytellingService.ts
│       ├── refactorService.ts
│       └── geminiInsightsService.ts
├── server.ts                     # Express entry point (serves docs/ and /api/* on port 3000)
├── package.json
├── tsconfig.json
└── .env.example
```

### Key Output Artifacts

Each analyzed repository produces four JSON files under `insights/<owner>/` on the `gh-pages` branch:

- `<repo>.json` — `UnifiedInsightsBundle` (metrics, subsystem health, alerts, predictions, bus factor, temporal coupling, test co-evolution, danger zone, and Gemini AI insights)
- `<repo>-suggestions.json` — `SuggestionsBundle` across project, subsystem, file (including merged AI refactor guides), and pattern scopes
- `<repo>-codemap.json` — 3D code map nodes/links, commit evolution timeline, AI evolution phases, and commit stories
- `<repo>-meta.json` — `head_sha`, `generated_at`, and `ai_status` used for cache validation and weekly cleanup

---

## Usage

### 1. Hosted Web App (GitHub Pages)

1. Open **[https://codewreckpro.github.io/Echelons_Code_Analysis_Tool/](https://codewreckpro.github.io/Echelons_Code_Analysis_Tool/)**.
2. Paste any public GitHub repository URL (for example, `https://github.com/zed-industries/gpui.git`) and click **Analyze**.
3. If an up-to-date analysis for that repository's default-branch `HEAD` SHA is already cached on `gh-pages`, results load immediately; otherwise Vercel dispatches the `Generate Insights` GitHub Actions workflow and streams progress until published.

### 2. Self-Hosting Setup (GitHub + Vercel)

1. **GitHub Repository Secrets** (**Settings → Secrets and variables → Actions → Repository secrets**):
   - `GEMINI_API_KEY`: Gemini API key used by `generate-insights.yml`.
2. **GitHub Pages** (**Settings → Pages**):
   - Set **Source** to **Deploy from a branch** → **`gh-pages`** → **`/ (root)`**.
3. **Vercel Deployment**:
   - Create a Vercel project with **Root Directory** set to `VercelAPI`.
   - Configure Vercel environment variables:
     - `GITHUB_PAT` — GitHub Personal Access Token with permission to trigger `workflow_dispatch` (`actions:write` / `repo`).
     - `GITHUB_OWNER` — GitHub username or organization hosting this repository.
     - `GITHUB_REPO` — Repository name (`Echelons_Code_Analysis_Tool`).
     - `ALLOWED_ORIGIN` — Your GitHub Pages origin (e.g., `https://codewreckpro.github.io`).
4. **Frontend API Target (`docs/config.js`)**:
   - Set `VERCEL_API_BASE` to your deployed Vercel project URL.

### 3. Local Development Server

Requirements: **Node.js 22+** (Node.js 24 recommended) and **git**.

```bash
git clone https://github.com/CodeWreckPro/Echelons_Code_Analysis_Tool.git
cd Echelons_Code_Analysis_Tool
npm install
cp .env.example .env
# Add GEMINI_API_KEY=... inside .env to enable Stage 2 AI synthesis
npm run dev
```

Open `http://localhost:3000`. In local mode, EchoLens serves the `docs/` frontend directly and reveals an **Analyze Workspace** button alongside local `/api/dispatch` and `/api/status` endpoints.

Available npm scripts:

- `npm run dev` — Starts the Express + TypeScript server (`tsx server.ts`) on port `3000`
- `npm run build` — Compiles TypeScript into `dist/` (`tsc`)
- `npm start` — Runs compiled production server (`node dist/server.js`)
- `npm run lint` — Type-checks the project (`tsc --noEmit`)

### 4. CLI Generation & Cache Cleanup

Run analysis on any local clone directly from the command line:

```bash
npx tsx scripts/generate-insights.ts \
  --repo-path /path/to/repo \
  --output-dir docs/insights/owner \
  --owner owner \
  --repo repo \
  --repo-url https://github.com/owner/repo.git
```

Prune cached insights older than 7 days:

```bash
node scripts/cleanup-insights.mjs --dir insights --days 7
```

### 5. Customizing AI Models & Budgets

Edit `config/ai.config.json` to change model aliases, token/character budgets, hotspot limits, or retry backoff without modifying application code:

```json
{
  "provider": "gemini",
  "apiKeyEnvVar": "GEMINI_API_KEY",
  "models": {
    "storytellingAndSummary": "gemini-3.5-flash-lite",
    "refactorAndArchitecture": "gemini-4-hydrogen"
  }
}
```

---

## License

This project is licensed under the **MIT License** (`Copyright (c) 2024 EchoLens`) — see the [LICENSE](LICENSE) file for the full text.
