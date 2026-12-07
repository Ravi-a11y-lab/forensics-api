import pytest
from fastapi.testclient import TestClient
from redis.exceptions import RedisError

from app.api.deps import get_counter_store
from app.core.config import settings
from app.core.security import hash_api_key
from app.main import app

client = TestClient(app)
FAKE = {"file": ("x.jpg", b"not an image")}
KEY = {"X-API-Key": "test-key"}


@pytest.fixture(autouse=True)
def frozen_clock(monkeypatch):
    # fixed clock so a test can never straddle a minute boundary
    monkeypatch.setattr("app.services.rate_limit._now", lambda: 1_000_000.0)


def post(headers):
    return client.post("/v1/analyses", files=FAKE, headers=headers)


def test_429_after_limit(monkeypatch):
    monkeypatch.setattr(settings, "rate_limit_per_minute", 2)
    codes = [post(KEY).status_code for _ in range(3)]
    assert codes == [415, 415, 429]
    assert "retry-after" in post(KEY).headers


def test_unauthenticated_requests_do_not_consume_budget(counter_store):
    post({})
    post({"X-API-Key": "wrong"})
    assert counter_store.counts == {}


def test_limiter_down_returns_503():
    class BrokenStore:
        def incr(self, key, ttl_seconds):
            raise RedisError("down")

    app.dependency_overrides[get_counter_store] = lambda: BrokenStore()
    assert post(KEY).status_code == 503


def test_each_key_has_own_budget(monkeypatch):
    monkeypatch.setattr(settings, "rate_limit_per_minute", 1)
    monkeypatch.setattr(
        settings,
        "api_key_hashes",
        f"{hash_api_key('key-a')},{hash_api_key('key-b')}",
    )
    a = {"X-API-Key": "key-a"}
    b = {"X-API-Key": "key-b"}
    assert post(a).status_code == 415
    assert post(a).status_code == 429
    assert post(b).status_code == 415