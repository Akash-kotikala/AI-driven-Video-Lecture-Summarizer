import os
import uvicorn
from api.app import app
from api_keys.loader import load_api_keys

__all__ = ["app"]

if __name__ == "__main__":
    load_api_keys()
    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "8000"))
    browser_host = "127.0.0.1" if host in ("0.0.0.0", "::") else host
    print(f"Open API docs in your browser at: http://{browser_host}:{port}/docs (or http://localhost:{port}/docs)")
    uvicorn.run("main:app", host=host, port=port, reload=False)
