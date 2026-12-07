import pytest

from app.api.deps import get_counter_store
from app.core.config import settings
from app.core.security import hash_api_key
from app.main import app
from tests.fakes import InMemoryCounterStore


@pytest.fixture(autouse=True)
def configured_api_key(monkeypatch):
    monkeypatch.setattr(settings, "api_key_hashes", hash_api_key("test-key"))


@pytest.fixture(autouse=True)
def counter_store():
    store = InMemoryCounterStore()
    app.dependency_overrides[get_counter_store] = lambda: store
    yield store
    app.dependency_overrides.clear()