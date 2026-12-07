import time
from dataclasses import dataclass
from typing import Protocol


def _now() -> float:
    return time.time()


class CounterStore(Protocol):
    def incr(self, key: str, ttl_seconds: int) -> int: ...


class RedisCounterStore:
    def __init__(self, client):
        self._client = client

    def incr(self, key: str, ttl_seconds: int) -> int:
        pipe = self._client.pipeline()  # MULTI/EXEC: both commands run atomically
        pipe.incr(key)
        pipe.expire(key, ttl_seconds)
        count, _ = pipe.execute()
        return int(count)


@dataclass(frozen=True)
class RateLimitResult:
    allowed: bool
    limit: int
    remaining: int
    retry_after: int


def check_rate_limit(
    store: CounterStore,
    client_id: str,
    limit: int,
    window_seconds: int = 60,
    now: float | None = None,
) -> RateLimitResult:
    now = _now() if now is None else now
    window = int(now // window_seconds)
    count = store.incr(f"rl:{client_id}:{window}", window_seconds * 2)
    return RateLimitResult(
        allowed=count <= limit,
        limit=limit,
        remaining=max(limit - count, 0),
        retry_after=window_seconds - int(now % window_seconds),
    )