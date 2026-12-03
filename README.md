# Zenith — Autonomous Multi-Hop Deep Research Engine

**Live Demo:** **[https://zenith-8ns2.onrender.com/](https://zenith-8ns2.onrender.com/)**  
*(Hosted on Render Free Tier — if the app has been idle for 15+ minutes, the first load may take ~20–30 seconds to wake up.)*

Zenith is an autonomous research web app built with **LangGraph**, **Google Gemini**, **Tavily Search**, and **FastAPI**. Instead of answering a question in one shot, Zenith breaks complex questions into sub-queries, searches and crawls live web pages, grades its own evidence, follows up on missing gaps across multiple hops, and writes a cited technical brief you can export as **Markdown** or **PDF**.

---

## What Makes It Different From a Standard Chatbot

- **Multi-Hop Cyclic Reasoning:** Uses a LangGraph state machine that searches, extracts claims, checks for knowledge gaps, and loops deeper until the topic is well covered (or hits a depth/step limit).
- **Dynamic Backtracking:** Scores each research hop for usefulness; weak branches are deprioritized so the engine pivots to better leads.
- **Persistent Semantic Cache:** Saves past search embeddings so repeated or semantically similar sub-queries reuse cached sources instantly without spending extra API credits.
- **Self-Critic & Source Verification:** Audits accumulated claims for confidence, completeness, and cross-source conflicts before writing the final report.
- **Live Streaming Workspace:** Streams every reasoning step in real time over Server-Sent Events (SSE) into a minimal 3-pane web UI with clickable `[1]`, `[2]` citations and one-click `.md` / `.pdf` export.

---

## How It Works

```mermaid
flowchart LR
    Q["User Query"] --> D["1. Deconstruct<br/>(3-5 search vectors)"]
    D --> S["2. Search & Crawl<br/>(Vector Cache + Tavily + BS4)"]
    S --> A["3. Analyze<br/>(Claims + Knowledge Gaps)"]
    A --> E["4. Self-Critic<br/>(Confidence & Completeness)"]
    E -->|"Gaps remain & within limits"| R["5. Recurse / Pivot<br/>(Next highest-priority gap)"]
    R --> D
    E -->|"Sufficient or max depth"| F["6. Synthesize Brief<br/>(Cited Markdown + PDF)"]
```

---

## Repository Guide (Where Everything Lives)

```text
Zenith/
├── server.py               # FastAPI web server, SSE streaming, security middleware & PDF API
├── main.py                 # Command-line interface (runs research & saves .md / .pdf locally)
├── static/
│   └── index.html          # Minimal 3-pane web workspace (Controls | Live Trace & Brief | Inspector)
├── src/
│   ├── state.py            # Typed state schema & Pydantic models (claims, sources, trajectory)
│   ├── graph.py            # LangGraph cyclic workflow definition & streaming pipeline runner
│   ├── nodes.py            # The 6 graph nodes (deconstruct, search, analyze, evaluate, recurse, finalize)
│   ├── llm.py              # Google GenAI SDK client with JSON mode, model failover & fallbacks
│   ├── search.py           # Tavily search wrapper + SSRF-guarded BeautifulSoup web crawler
│   ├── memory.py           # Persistent semantic vector cache (Gemini embeddings + local fallback)
│   └── pdf_generator.py    # Publication-style PDF report generator (fpdf2)
├── test_zenith.py          # Automated test suite (core pipeline, memory, crawler, PDF, FastAPI)
├── Dockerfile              # Production container image (Python 3.12)
├── render.yaml             # Render.com Blueprint deployment config
├── requirements.txt        # Python dependencies
└── .env.example            # Template for required environment variables
```

### Quick File Reference for Evaluators

| Want to inspect... | Open this file |
| :--- | :--- |
| Cyclic LangGraph workflow & routing rules | [`src/graph.py`](src/graph.py) and [`src/nodes.py`](src/nodes.py) |
| Gemini prompting, JSON mode & quota failover | [`src/llm.py`](src/llm.py) |
| Semantic vector caching & cosine similarity | [`src/memory.py`](src/memory.py) |
| Web search, HTML crawling & SSRF checks | [`src/search.py`](src/search.py) |
| FastAPI SSE endpoints, rate limits & CSP headers | [`server.py`](server.py) |
| Frontend 3-pane UI & live citation rendering | [`static/index.html`](static/index.html) |
| Automated end-to-end & API tests | [`test_zenith.py`](test_zenith.py) |

---

## Tech Stack

- **Orchestration:** LangGraph (`StateGraph`)
- **LLM & Embeddings:** Google GenAI SDK (`gemini-3.5-flash-lite` primary with automatic multi-model fallback; `models/gemini-embedding-001` with local n-gram fallback)
- **Search & Crawling:** Tavily API + `BeautifulSoup4` (parallelized with `ThreadPoolExecutor`)
- **Backend & Frontend:** FastAPI, Uvicorn, Server-Sent Events (SSE), HTML/CSS/JS with `marked` + `DOMPurify`
- **Export & Deployment:** `fpdf2`, Docker, Render

---

## Built-In Safeguards

- **Frontend XSS Protection:** LLM/web-derived Markdown is sanitized with `DOMPurify` before rendering, and external links are restricted to `http://` and `https://`.
- **Crawler Safety:** Blocks private/loopback IP ranges (SSRF protection), caps downloads at 1.5 MB, and enforces short socket timeouts.
- **API Protection:** Includes per-IP rate limiting, concurrent run caps, query length limits, same-origin checks on `POST` endpoints, and security response headers (`CSP`, `X-Frame-Options`, `nosniff`).
- **Quota Resilience:** Automatically fails over across Gemini models on timeouts or `429` limits, and falls back deterministically so runs never crash mid-research.

---

## Run Locally

### 1. Clone & install
```bash
git clone https://github.com/Sandeep1108c/Zenith.git
cd Zenith
pip install -r requirements.txt
```

### 2. Configure API keys
Copy `.env.example` to `.env` and add your keys:
```env
TAVILY_API_KEY=your_tavily_api_key
GOOGLE_API_KEY=your_google_gemini_api_key
CHROMA_PERSIST_DIR=./chroma_db
MAX_SEARCH_DEPTH=3
```

### 3. Start the web app
```bash
python server.py
```
Open **http://localhost:8000** in your browser.

### 4. Optional: Run from CLI or run tests
```bash
# CLI research (saves research_report.md and research_report.pdf)
python main.py "How does cyclic LangGraph state orchestration improve Agentic RAG?" --depth 2

# Automated test suite
python test_zenith.py
```

---

## Deployment

Ready for free Docker-based hosting out of the box:
- **Render:** Connect this repository as a Blueprint using [`render.yaml`](render.yaml) and set `TAVILY_API_KEY` and `GOOGLE_API_KEY` in Environment Variables.
- **Hugging Face Spaces / Railway:** Deploy directly using the included [`Dockerfile`](Dockerfile) (listens on `${PORT:-7860}`).
