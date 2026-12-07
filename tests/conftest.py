import pytest

from app.core.config import settings
from app.core.security import hash_api_key


@pytest.fixture(autouse=True)
def configured_api_key(monkeypatch):
    monkeypatch.setattr(settings, "api_key_hashes", hash_api_key("test-key"))