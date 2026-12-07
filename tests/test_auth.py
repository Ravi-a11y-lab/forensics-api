from fastapi.testclient import TestClient

from app.core.config import settings
from app.core.security import hash_api_key, is_valid_key
from app.main import app

anon = TestClient(app)
FAKE = {"file": ("x.jpg", b"not an image")}


def test_health_is_public():
    assert anon.get("/health").status_code == 200


def test_post_without_key_is_401():
    assert anon.post("/v1/analyses", files=FAKE).status_code == 401


def test_get_without_key_is_401():
    assert anon.get("/v1/analyses/abc").status_code == 401


def test_wrong_key_is_401():
    r = anon.post("/v1/analyses", files=FAKE, headers={"X-API-Key": "wrong"})
    assert r.status_code == 401


def test_valid_key_passes_auth(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "upload_dir", tmp_path)
    r = anon.post("/v1/analyses", files=FAKE, headers={"X-API-Key": "test-key"})
    assert r.status_code == 415  # got past auth, then rejected as non-media


def test_no_keys_configured_fails_closed(monkeypatch):
    monkeypatch.setattr(settings, "api_key_hashes", "")
    r = anon.post("/v1/analyses", files=FAKE, headers={"X-API-Key": "test-key"})
    assert r.status_code == 401


def test_hash_is_deterministic_sha256():
    assert hash_api_key("k") == hash_api_key("k")
    assert len(hash_api_key("k")) == 64


def test_is_valid_key():
    allowed = {hash_api_key("good")}
    assert is_valid_key("good", allowed)
    assert not is_valid_key("bad", allowed)
    assert not is_valid_key("good", set())