# API Keys Configuration

Place your API keys in `api_keys/.env` (never commit `api_keys/.env` to version control).

1. Open `api_keys/.env` (or copy `api_keys/.env.example` to `api_keys/.env`).
2. Fill in at least one LLM provider key:
   - `GEMINI_API_KEY` (or `GOOGLE_API_KEY`)
   - `OPENROUTER_API_KEY` (or `OPENAI_API_KEY`)
   - `HUGGINGFACE_API_KEY` (or `HF_TOKEN`)
3. Optionally set `API_ACCESS_KEY` if you want FastAPI endpoints to require an `X-API-Key` header in production.

In cloud deployments (Docker, Render, Railway, Cloud Run, AWS), you can set the same variables directly in your platform's environment settings—OS environment variables always take precedence over `.env` files.
