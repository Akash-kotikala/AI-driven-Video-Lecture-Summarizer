import os
from pathlib import Path
from typing import Dict, Optional
from dotenv import dotenv_values

API_KEYS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = API_KEYS_DIR.parent
API_KEYS_ENV_PATH = API_KEYS_DIR / ".env"
ROOT_ENV_PATH = PROJECT_ROOT / ".env"

_PLACEHOLDER_MARKERS = (
    "your_gemini_api_key_here",
    "your_google_api_key_here",
    "your_openrouter_api_key_here",
    "your_huggingface_api_key_here",
    "your_api_key_here",
    "changeme",
    "replace_me",
    "<your",
)


def is_valid_api_key(value: Optional[str], min_length: int = 6) -> bool:
    """Return True if value looks like a real API key rather than empty or a template placeholder."""
    if not value:
        return False
    cleaned = value.strip().strip('"\'')
    if len(cleaned) < min_length:
        return False
    lowered = cleaned.lower()
    return not any(marker in lowered for marker in _PLACEHOLDER_MARKERS)


def _apply_env_file(path: Path) -> None:
    if not path.is_file():
        return
    values = dotenv_values(path)
    for key, val in values.items():
        if not key or val is None:
            continue
        cleaned_val = val.strip()
        if not cleaned_val:
            continue
        existing = os.environ.get(key, "").strip()
        # Only populate if OS env var is unset or empty/placeholder so cloud env vars always win.
        if not existing or not is_valid_api_key(existing, min_length=1):
            os.environ[key] = cleaned_val


def load_api_keys() -> Dict[str, str]:
    """
    Load API keys and configuration from `api_keys/.env` (primary) and root `.env` (fallback),
    preserving any real values already injected via OS environment variables.
    """
    _apply_env_file(API_KEYS_ENV_PATH)
    _apply_env_file(ROOT_ENV_PATH)
    return {
        "GEMINI_API_KEY": get_gemini_api_key(),
        "OPENROUTER_API_KEY": get_openrouter_api_key(),
        "HUGGINGFACE_API_KEY": get_huggingface_api_key(),
    }


def get_gemini_api_key() -> str:
    val = (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip()
    return val if is_valid_api_key(val, min_length=10) else ""


def get_openrouter_api_key() -> str:
    val = (os.getenv("OPENROUTER_API_KEY") or os.getenv("OPENAI_API_KEY") or "").strip()
    return val if is_valid_api_key(val, min_length=10) else ""


def get_huggingface_api_key() -> str:
    val = (os.getenv("HUGGINGFACE_API_KEY") or os.getenv("HF_TOKEN") or "").strip()
    return val if is_valid_api_key(val, min_length=6) else ""


def get_api_access_key() -> str:
    val = (os.getenv("API_ACCESS_KEY") or "").strip()
    return val if is_valid_api_key(val, min_length=6) else ""


def get_provider_status() -> Dict[str, bool]:
    """Return boolean availability of each configured provider without exposing secret values."""
    load_api_keys()
    return {
        "gemini": bool(get_gemini_api_key()),
        "openrouter": bool(get_openrouter_api_key()),
        "huggingface": bool(get_huggingface_api_key()),
    }


def has_any_llm_key() -> bool:
    status = get_provider_status()
    return any(status.values())
