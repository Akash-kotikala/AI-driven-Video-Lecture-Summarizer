# AI-Driven Video Lecture Summarizer

A modular, multi-modal lecture video summarization pipeline built with **LangGraph**, **LangChain**, **FastAPI**, **React**, and **Hugging Face** local models.

---

## Workflow Diagram

```mermaid
graph TD
    START --> TranscriptNode
    TranscriptNode --> CleaningNode
    CleaningNode --> ChunkingNode
    ChunkingNode --> VisualCueNode

    VisualCueNode -->|cues exist| VisionNode
    VisualCueNode -->|no cues| FusionNode

    VisionNode --> FusionNode
    FusionNode --> LocalSummaryNode
    LocalSummaryNode --> GlobalSummaryNode
    GlobalSummaryNode --> FAIVNode
    FAIVNode --> EvaluationNode
    EvaluationNode --> END
```

---

## Project Structure

```text
project/
├── main.py                    # FastAPI ASGI entrypoint (`uvicorn main:app`)
├── app.py                     # Optional Streamlit frontend
├── graph.py                   # LangGraph workflow definition & conditional routing
├── state.py                   # Global state definitions & type definitions
├── requirements.txt           # Python dependencies
├── Dockerfile                 # Multi-stage production container (React + FastAPI)
├── .dockerignore              # Docker build exclusions
├── frontend/                  # Minimal React + Vite frontend
├── api_keys/                  # Dedicated API keys & secrets configuration folder
│   ├── __init__.py
│   ├── loader.py              # Loads api_keys/.env (with OS env var precedence)
│   ├── .env.example           # Template environment variables file
│   ├── .env                   # Your local API keys (gitignored)
│   └── README.md
├── api/                       # FastAPI application package
│   ├── __init__.py
│   ├── app.py                 # FastAPI app, CORS, static React serving, and API routes
│   ├── schemas.py             # Pydantic request/response schemas
│   ├── security.py            # Optional X-API-Key / Bearer authentication
│   └── service.py             # Pipeline runner and upload validation
├── nodes/                     # LangGraph workflow nodes
├── evaluation/                # G-Eval & BERTScore evaluators
└── utils/                     # LLM wrappers, transcript, video, logging, export
```

---

## Configure API Keys (`api_keys/` Folder)

Add your keys to `api_keys/.env` (created from `api_keys/.env.example`, gitignored):

```env
GEMINI_API_KEY=your_key_here
OPENROUTER_API_KEY=
HUGGINGFACE_API_KEY=
API_ACCESS_KEY=
```

> **Production / Cloud Deployment**: Set these variables in your platform's environment settings. OS environment variables always take precedence over `.env` files.

---

## Run with FastAPI + React

1. **Install Backend Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Build the React Frontend (served directly by FastAPI at `/`)**:
   ```bash
   cd frontend
   npm install
   npm run build
   cd ..
   ```

3. **Start the FastAPI Server**:
   ```bash
   uvicorn main:app --host 127.0.0.1 --port 8000
   ```
   - React App: `http://localhost:8000/`
   - Swagger Docs: `http://localhost:8000/docs`

   *(Optional frontend dev mode with hot reload on `http://localhost:5173`: run `npm run dev` inside `frontend/` while FastAPI runs on port `8000`.)*

4. **Available FastAPI Endpoints**:
   - `GET /health` — Service health, graph readiness, and configured LLM provider flags
   - `GET /api/info` — API metadata
   - `POST /api/v1/summarize` — Summarize a YouTube URL, video ID, or local path
   - `POST /api/v1/summarize/upload` — Upload a video/audio file and summarize
   - `POST /api/v1/export/{fmt}` — Download summary as `md`, `txt`, or `pdf`

5. **Docker Deployment**:
   ```bash
   docker build -t video-lecture-summarizer .
   docker run -p 8000:8000 --env-file api_keys/.env video-lecture-summarizer
   ```

---

## Run Tests

```bash
python -m unittest test_fastapi.py
python -m unittest test_nodes.py
python -m unittest test_faiv_checker.py
```
