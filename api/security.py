import secrets
from typing import Optional
from fastapi import Header, HTTPException, status
from api_keys.loader import get_api_access_key, load_api_keys


def verify_api_access(
    x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
    authorization: Optional[str] = Header(default=None, alias="Authorization"),
) -> None:
    """
    Validate request credentials when `API_ACCESS_KEY` is configured.
    If `API_ACCESS_KEY` is unset, endpoint access is open for local development.
    """
    load_api_keys()
    expected = get_api_access_key()
    if not expected:
        return

    provided = (x_api_key or "").strip()
    if not provided and authorization:
        scheme, _, token = authorization.partition(" ")
        if scheme.lower() == "bearer":
            provided = token.strip()

    if not provided or not secrets.compare_digest(provided, expected):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing API key. Provide X-API-Key header or Bearer token.",
        )
