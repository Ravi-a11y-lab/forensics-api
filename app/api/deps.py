from fastapi import Header, HTTPException

from app.core.config import settings
from app.core.security import is_valid_key


def require_api_key(x_api_key: str | None = Header(default=None)) -> None:
    if not x_api_key or not is_valid_key(x_api_key, settings.api_key_hash_set):
        raise HTTPException(
            status_code=401,
            detail="Invalid or missing API key",
            headers={"WWW-Authenticate": "ApiKey"},
        )