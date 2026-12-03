# Zenith — Trajectory-Level Autonomous Deep Research Engine

Zenith is an autonomous multi-hop deep research engine built with **LangGraph**, **Google Gemini**, **Tavily Search**, and **Semantic Trajectory Memory**. It decomposes complex technical queries into dependency sub-problems, executes frontier-ordered multi-hop web searches and safety-bounded page crawling, dynamically backtracks on low-utility hops, verifies claims with a Self-Critic node, and streams live reasoning traces via **FastAPI + Server-Sent Events (SSE)** into a minimal 3-pane workspace designed with **Google Stitch**.

---

## Architecture

- **Reasoning Graph (`src/graph.py`, `src/nodes.py`, `src/state.py`)**: Stateful cyclic LangGraph workflow (`decompose` -> `plan_hop` -> `search` -> `crawl` -> `extract` -> `evaluate` -> `synthesize`) with frontier queue ordering, dynamic utility backtracking (`hop_utility_score < 0.35`), and recursion guard (`max_steps`).
- **Gemini Client (`src/llm.py`)**: `google-genai` SDK wrapper (`gemini-3.5-flash` primary with automatic fallback across flash-lite/flash tiers).
- **Search & Crawl (`src/search.py`)**: Tavily discovery + SSRF-guarded `BeautifulSoup4` content extraction.
- **Semantic Memory (`src/memory.py`)**: Persistent trajectory-level vector store (`./chroma_db/zenith_semantic_store.json` + optional `chromadb` backend) using `models/gemini-embedding-001` with local n-gram fallback.
- **Minimal Web UI (`server.py`, `static/index.html`)**: FastAPI + SSE backend serving a 3-pane minimal research workspace (`stitch_design/` generated via Stitch MCP):
  - **Left Rail (`264px`)**: Query presets, depth/step controls, domain filters, Semantic Cache metrics, and live Explored Trajectory tree.
  - **Center Stage**: Minimal command bar, collapsible **Thought Accordion** streaming live stage status and trajectory logs, and a **Newsreader** editorial Technical Brief with clickable `[n]` citation chips and `.md` / `.pdf` export (`src/pdf_generator.py`).
  - **Right Context Drawer**: Tabbed inspector for **Sources**, **Claims**, **Critic** scorecard, and **Memory** semantic probe/purge.

---

## Local Setup & Running

### 1. Environment Variables
Create `.env` in `D:\Zenith` (or export variables in your shell):

```env
TAVILY_API_KEY=your_tavily_api_key
GOOGLE_API_KEY=your_google_api_key
CHROMA_PERSIST_DIR=./chroma_db
MAX_SEARCH_DEPTH=3
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the FastAPI Web UI (Recommended)

```bash
python server.py
```

Open `http://localhost:8000` in your browser.

### 4. Run via CLI

```bash
python main.py "How does cyclic LangGraph state orchestration improve Agentic RAG?" --depth 2 --mode advanced
```

Generates `research_report.md` and `research_report.pdf` in the working directory.

### 5. Run Automated Tests

```bash
python test_zenith.py
```

---

## Free Production Deployment Options (No Streamlit)

Zenith is containerized with a single [Dockerfile](Dockerfile) (`python:3.12-slim`) and FastAPI/Uvicorn entry point so you can deploy cleanly on modern free tiers:

### Option A: Hugging Face Spaces (Docker SDK — Most Generous Free Hardware)
Free **16 GB RAM / 2 vCPU** with native SSE streaming support and persistent container port `7860`:
1. Create a new **Space** on Hugging Face and select **Docker** as the SDK.
2. Push this repository (`Dockerfile`, `server.py`, `static/`, `src/`, `requirements.txt`).
3. Add `TAVILY_API_KEY` and `GOOGLE_API_KEY` under **Space Settings -> Variables and secrets**.
4. The included `Dockerfile` binds automatically to `${PORT:-7860}`.

### Option B: Render.com Free Web Service (`render.yaml`)
Zero-config blueprint deployment via [render.yaml](render.yaml):
1. Push this repo to GitHub/GitLab.
2. In Render Dashboard, click **New -> Blueprint** and select the repo.
3. Supply `TAVILY_API_KEY` and `GOOGLE_API_KEY` when prompted.
4. Health check automatically polls `/api/health`.

### Option C: Railway / Koyeb Free Tier
Deploy straight from the `Dockerfile`. Both platforms inject `PORT` automatically, which `Dockerfile` reads via `--port ${PORT:-7860}`.

---

## Stitch MCP Design Sync

UI tokens and desktop structure are archived in `stitch_design/` (`project_info.json`, `stitch_screen.html`, `stitch_preview.png`) via `stitch_sync.py`.
