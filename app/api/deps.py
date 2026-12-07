from functools import lru_cache

import redis
from fastapi import Depends, Header, HTTPException, Response
from redis.exceptions import RedisError

from app.core.config import settings
from app.core.security import hash_api_key, is_valid_key
from app.services.rate_limit import CounterStore, RedisCounterStore, check_rate_limit


def require_api_key(x_api_key: str | None = Header(default=None)) -> str:
    if not x_api_key or not is_valid_key(x_api_key, settings.api_key_hash_set):
        raise HTTPException(
            status_code=401,
            detail="Invalid or missing API key",
            headers={"WWW-Authenticate": "ApiKey"},
        )
    return hash_api_key(x_api_key)[:16]  # stable client id, never the raw key


@lru_cache
def get_counter_store() -> CounterStore:
    client = redis.Redis.from_url(
        settings.redis_url, socket_connect_timeout=2, socket_timeout=2
    )
    return RedisCounterStore(client)


def enforce_rate_limit(
    response: Response,
    client_id: str = Depends(require_api_key),
    store: CounterStore = Depends(get_counter_store),
) -> str:
    try:
        result = check_rate_limit(store, client_id, settings.rate_limit_per_minute)
    except RedisError:
        raise HTTPException(status_code=503, detail="Rate limiter unavailable, retry later")
    response.headers["X-RateLimit-Remaining"] = str(result.remaining)
    if not result.allowed:
        raise HTTPException(
            status_code=429,
            detail="Rate limit exceeded",
            headers={"Retry-After": str(result.retry_after)},
        )
    return client_id